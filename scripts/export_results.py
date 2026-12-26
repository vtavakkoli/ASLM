#!/usr/bin/env python3
"""Export shareable ASLM metrics. Never copy raw logs, paths or model outputs."""
import argparse
import json
import math
from pathlib import Path
import re
import zipfile

VARIANTS = {"dense", "spectral", "adaptive", "native", "progressive"}
BACKENDS = {"auto", "coo", "csr", "triton"}
JOB = r"(?:dense|spectral|adaptive|native|progressive)--?\d+"
PHASE = r"(?:train|eval|full|progressive)"
REPORT_NAME = re.compile(JOB + "-" + PHASE + r"\.json")
LOG_NAME = re.compile(JOB + "-" + PHASE + r"\.log")
NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
TRAIN = re.compile(r"Train \d+/\d+ loss=" + NUMBER + r" next_nll=" + NUMBER + r" ETA=\d+s")
EVAL = re.compile(r"Eval \d+/\d+ exact=(?:True|False) speedup=" + NUMBER + r"x ETA=\d+s")

CONFIG = "vocab_size d_model heads layers context ff_mult tile k max_k horizon"
METRICS = "nll perplexity accuracy tokens step"
SUMMARY = ("completed expected all_exact speedup greedy_tps speculative_tps proposed accepted "
           "baseline_calls speculative_calls eligible_for_speedup_claim acceptance")
ARGS = "epsilon no_quantize windows prompts tokens width confidence repeats seed"
ROW = "exact baseline_seconds speculative_seconds baseline_calls speculative_calls proposed accepted"
KERNEL = "max_abs_error within_tolerance sparse_ms dense_ms median_ms"
STORAGE = "stored_bytes expanded_cache_bytes"


def numbers(obj, fields):
    if not isinstance(obj, dict):
        return {}
    return {k: obj[k] for k in fields.split()
            if k in obj and (type(obj[k]) in (bool, int) or
                             (type(obj[k]) is float and math.isfinite(obj[k])))}


def safe_config(obj):
    out = numbers(obj, CONFIG)
    if obj.get("variant") in VARIANTS:
        out["variant"] = obj["variant"]
    return out


def safe_report(report, corpus_ids):
    meta = report.get("data", {})
    # Retain corpus equality within this archive, not original dataset paths or hashes.
    signature = json.dumps(meta, sort_keys=True)
    corpus = corpus_ids.setdefault(signature, len(corpus_ids) + 1)
    data = {"corpus_id": corpus, **numbers(meta, "vocab_size eos_id")}
    for key in ("tokens", "documents"):
        data[key] = numbers(meta.get(key), "train val test")
    data["source"] = meta.get("source") if meta.get("source") in (
        "synthetic", "roneneldan/TinyStories") else "other"
    data["tokenizer"] = "utf8-byte-v1" if meta.get("tokenizer") == "utf8-byte-v1" else "other"

    args = report.get("args", {})
    safe_args = numbers(args, ARGS)
    if args.get("epsilon") is None:
        safe_args["epsilon"] = None
    if args.get("backend") in BACKENDS:
        safe_args["backend"] = args["backend"]
    if re.fullmatch(r"(?:cpu|cuda(?::\d+)?)", str(args.get("device", ""))):
        safe_args["device"] = "cpu" if args["device"] == "cpu" else "cuda"
    out = {"config": safe_config(report.get("config", {})), "data": data,
           "args": safe_args, **numbers(report, "trainable_parameters training_tensor_bytes peak_cuda_bytes"),
           "summary": numbers(report.get("summary"), SUMMARY)}
    for key in ("packed", "unpacked", "quality_delta"):
        out[key] = numbers(report.get(key), METRICS)
    out["spectral_storage"] = numbers(report.get("spectral_storage"), STORAGE)
    tiers = report.get("tier_counts_including_warmup_and_quality", {})
    out["tier_counts_including_warmup_and_quality"] = {
        k: v for k, v in tiers.items() if k.isdigit() and type(v) is int}
    kernel = report.get("kernel")
    if isinstance(kernel, dict):
        reduced = numbers(kernel, KERNEL)
        if kernel.get("backend") in BACKENDS:
            reduced["backend"] = kernel["backend"]
        shape = kernel.get("shape")
        if isinstance(shape, list) and all(type(n) is int for n in shape):
            reduced["shape"] = shape
        reduced["backend_comparison"] = {}
        for backend, metrics in kernel.get("backend_comparison", {}).items():
            if backend in BACKENDS:
                item = numbers(metrics, KERNEL)
                if "error" in metrics:
                    item["failed"] = True
                reduced["backend_comparison"][backend] = item
        out["kernel"] = reduced
    else:
        out["kernel"] = None
    out["generation"] = []
    for row in report.get("generation", []):
        item = numbers(row, ROW)
        for key in ("greedy_tokens", "speculative_tokens"):
            if isinstance(row.get(key), list):
                item[key + "_count"] = len(row[key])
        out["generation"].append(item)
    return out


def safe_status(status):
    out = numbers(status, "total finished elapsed_seconds")
    out["jobs"] = {}
    for name, info in status.get("jobs", {}).items():
        if not re.fullmatch(JOB, name):
            continue
        item = numbers(info, "exit_code")
        if info.get("status") in {"queued", "running", "passed", "failed"}:
            item["status"] = info["status"]
        if info.get("phase") in {"train", "eval", "full", "progressive"}:
            item["phase"] = info["phase"]
        if "error" in info:
            item["failure_details_removed"] = True
        out["jobs"][name] = item
    return out


def safe_log(path):
    lines = []
    with path.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if TRAIN.fullmatch(line) or EVAL.fullmatch(line):
                lines.append(line)
            elif line.startswith("Validation "):
                try:
                    value = numbers(json.loads(line[len("Validation "):]), METRICS)
                except (ValueError, TypeError):
                    continue
                if value:
                    lines.append("Validation " + json.dumps(value, sort_keys=True))
    return "\n".join(lines) + "\n" if lines else ""


def export(run, output):
    if not run.is_dir():
        raise ValueError("run directory not found")
    # Read regular, non-symlink files only. Unknown JSON names are anonymized.
    entries = {}
    counts = {"reports": 0, "progress_logs": 0, "status": 0}
    corpus_ids = {}
    for path in sorted(run.iterdir()):
        if path.is_symlink() or not path.is_file():
            continue
        if path.suffix == ".json":
            try:
                content = json.loads(path.read_text(encoding="utf-8"))
            except (ValueError, UnicodeError):
                continue
            if not isinstance(content, dict):
                continue
            if path.name == "status.json":
                entries["results/status.json"] = json.dumps(safe_status(content), indent=2)
                counts["status"] += 1
            elif "summary" in content and "config" in content:
                counts["reports"] += 1
                name = path.name if REPORT_NAME.fullmatch(path.name) else f"report-{counts['reports']:03d}.json"
                entries["results/" + name] = json.dumps(safe_report(content, corpus_ids), indent=2)
        elif LOG_NAME.fullmatch(path.name):
            log = safe_log(path)
            if log:
                entries["results/" + path.name] = log
                counts["progress_logs"] += 1
    if not entries:
        raise ValueError("no shareable reports, status or progress logs found")
    entries["results/export_manifest.json"] = json.dumps({
        "format": "aslm-shareable-v1", **counts,
        "privacy": "Allowlisted metrics only; raw data, commands, token IDs, paths and free-form errors excluded."
    }, indent=2)
    if output.suffix != ".zip":
        raise ValueError("output must end in .zip")
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_DEFLATED) as z:
        for name, body in entries.items():
            z.writestr(name, body + "\n")
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    counts = export(args.run, args.output)
    print(json.dumps(counts))
    print("Shareable archive:", args.output)


if __name__ == "__main__":
    main()
