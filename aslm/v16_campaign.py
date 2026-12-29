"""Forced full-FFN spectral conversion; analytical recovery and panel KD."""
import argparse
import json
import random
import time
from pathlib import Path
from types import SimpleNamespace

import torch

from .v14_campaign import freeze, heldout, load_pair, speed, relative_gate
from .v14_ops import backbone
from .v13_protocol import write_json
from .v15_campaign import (AdaptiveFFN, activation_error, block_cov, capture_input,
    cleanup, converted, load_patch, safe_audit, save_patch, set_precision,
    snapshot, sync, train_local, windows)
from .v15_ops import count_params
from .v16_ops import ridge_fit


def read(path):
    return json.loads(Path(path).read_text())


def settings(config, output):
    a = SimpleNamespace(**config)
    a.output = Path(output)
    a.device = "cuda:0"
    a.torch_dtype = getattr(torch, a.dtype)
    a.basis_lr_scale = .1
    a.basis_reg = .001
    a.align_weight = 0.
    a.temperature = 2.
    a.sync_layers = 1
    a.sync_sweeps = 1
    a.sync_nll_slack = 0.
    a.max_ppl_ratio = 1.
    a.incremental_ppl_ratio = 1.
    a.lr_start = 1e-4
    a.lr_end = 5e-6
    a.prompts = 3
    a.repeats = 3
    a.tokens = 128
    return a


def atomic_save(payload, path):
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    try:
        torch.save(payload, tmp)
        tmp.replace(path)
    finally:
        if tmp.exists():
            tmp.unlink()


def prepare(cfg, out):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(cfg["meta"]["model"], revision=cfg["meta"]["revision"],
                                     trust_remote_code=False)
    data = {}
    for split, count, seed in [("train", cfg["train_windows"], cfg["seed"]),
                               ("validation", cfg["screen_windows"], cfg["seed"]+1),
                               ("test", cfg["confirm_windows"], cfg["seed"]+2)]:
        print(f"Preparing {split}: {count} windows", flush=True)
        data[split] = windows(tok, split, count, cfg["context"], seed)
    atomic_save(data, out / "windows.pt")


@torch.no_grad()
def capture(teacher, index, data, a):
    old = backbone(teacher).layers[index].mlp
    ci = cd = None
    rows = []
    for j, w in enumerate(data):
        x, _ = capture_input(teacher, index, w, a.device)
        z = old.act_fn(old.gate_proj(x)) * old.up_proj(x)
        y = old.down_proj(z)
        if j < len(data) - a.local_holdout:
            c, d = block_cov(x), block_cov(z)
            ci = c if ci is None else ci + c
            cd = d if cd is None else cd + d
        rows.append((x.cpu(), y.cpu(), y.cpu()))
        if (j+1) % 16 == 0 or j+1 == len(data):
            print(f"Layer {index+1:02d}: capture {j+1}/{len(data)}", flush=True)
    n = len(data) - a.local_holdout
    return ci/n, cd/n, rows[:n], rows[n:]


@torch.no_grad()
def analytical(candidate, old, train, val, a):
    initial = activation_error(candidate, val, a)
    best = initial
    anchor = snapshot(candidate)
    chosen = anchor
    results = []
    # The down projection is refitted against the compressed *nonlinear* input.
    def gu_samples():
        for row in train:
            x = row[0].to(a.device)
            yield x, torch.cat([old.gate_proj(x), old.up_proj(x)], dim=-1)

    def down_samples():
        for row in train:
            x, y = row[0].to(a.device), row[1].to(a.device)
            gate, up = candidate.gate_up(x).split(candidate.intermediate_size, dim=-1)
            yield candidate.act_fn(gate) * up, y

    for lam in (.01, .1):
        candidate.load_state_dict(anchor)
        try:
            ridge_fit(candidate.gate_up, gu_samples(), lam)
            ridge_fit(candidate.down, down_samples(), lam)
            score = activation_error(candidate, val, a)
            results.append({"ridge":lam, "validation_loss":score})
            if score < best:
                chosen = snapshot(candidate)
                best = score
        except (torch.linalg.LinAlgError, FloatingPointError) as exc:
            results.append({"ridge":lam, "error":repr(exc)})
    candidate.load_state_dict(chosen)
    return {"initial_loss":initial, "best_loss":best, "attempts":results}


def local(cfg, out, k, indices):
    import transformers
    from transformers import AutoModelForCausalLM
    a = settings(cfg, out)
    meta = cfg["meta"]
    if transformers.__version__ != meta["transformers"]:
        raise RuntimeError("Transformers version differs from pinned V15 teacher")
    all_data = torch.load(out.parent/"windows.pt", weights_only=True)
    data = all_data["train"]
    teacher = freeze(AutoModelForCausalLM.from_pretrained(meta["model"],
        revision=meta["revision"], dtype=a.torch_dtype, trust_remote_code=False).to(a.device))
    if len(backbone(teacher).layers) != 24:
        raise RuntimeError("expected 24-layer Qwen teacher")
    for i in indices:
        sample = random.Random(a.seed + i).sample(data, a.calibration_windows)
        ci, cd, train, val = capture(teacher, i, sample, a)
        old = backbone(teacher).layers[i].mlp
        candidate = AdaptiveFFN(old, ci, cd, k, method="learned")
        if count_params(candidate) >= count_params(old):
            raise RuntimeError("forced layer is not compressed")
        ridge = analytical(candidate, old, train, val, a)
        attempt = train_local(candidate, train, val, a, a.local_steps)
        print(f"Layer {i+1:02d} K{k} ridge {ridge['initial_loss']:.6f}->{ridge['best_loss']:.6f}; "
              f"local {attempt['best_validation_loss']:.6f}", flush=True)
        if out.name == "smoke":
            layer = backbone(teacher).layers[i]
            layer.mlp = candidate
            try:
                audit = safe_audit(teacher, all_data["validation"], a)
                write_json(out/"cache-audit.json",audit)
                if not audit["passed"]:
                    raise RuntimeError("single-layer cache audit failed")
            finally:
                layer.mlp = old
        entry = {"layer":i, "k":k, "backend":"torch", "method":"learned",
                 "state":snapshot(candidate)}
        atomic_save(entry, out/f"layer-{i:02d}.pt")
        write_json(out/f"layer-{i:02d}.json", {"layer":i,"k":k,"ridge":ridge,
                  "local":attempt,"token_exposures":a.local_steps*a.context})
        del candidate, ci, cd, train, val, entry
        cleanup()


def pair(cfg):
    meta = cfg["meta"]
    t, s, tok, actual, _ = load_pair(meta["model"], meta["revision"],
                                  getattr(torch,cfg["dtype"]), "cuda:0")
    for key in ("model","revision","transformers","parameters","dtype"):
        if actual[key] != meta[key]:
            raise RuntimeError(f"mismatched teacher {key}")
    return t, s, tok


def synchronize(cfg, out, k, deadline):
    a = settings(cfg, out)
    data = torch.load(out.parent/"windows.pt", weights_only=True)
    teacher, student, _ = pair(cfg)
    patch = out/"candidate-patch.pt"
    entries = [torch.load(out/f"layer-{i:02d}.pt", weights_only=True) for i in range(24)]
    if [(e["layer"],e["k"]) for e in entries] != [(i,k) for i in range(24)]:
        raise RuntimeError("incomplete or inconsistent forced replacement")
    atomic_save({"format":"aslm-v15-patch-v1","teacher":cfg["meta"],"entries":entries}, patch)
    del entries
    load_patch(student, patch, cfg["meta"]["revision"])
    if len(converted(student)) != 24:
        raise RuntimeError("all 24 FFNs must be spectral")
    # Keep one consolidated checkpoint; do not retain all 24 duplicate shards.
    for i in range(24):
        (out/f"layer-{i:02d}.pt").unlink()
    base = heldout(teacher, data["validation"], a.device, a.keep)
    current = heldout(student, data["validation"], a.device, a.keep)
    initial = current
    audit = safe_audit(student, data["validation"], a)
    rows = []
    exposures = 0
    started = time.monotonic()
    def report():
        write_json(out/"rank.json", {"rank":k,"layers":len(converted(student)),
            "parameters":count_params(student),"baseline":base,"initial":initial,
            "screen":current,"ppl_ratio":current["perplexity"]/base["perplexity"],
            "cache_passed":audit["passed"],"cache":audit,"sync_token_exposures":exposures,
            "sync_panels":len(rows),"accepted_panels":sum(r["status"]=="passed" for r in rows),
            "seconds":time.monotonic()-started})
    report()
    if not audit["passed"]:
        print(f"K{k}: initial cache audit rejected; no qualified candidate",flush=True)
        return
    a.lr_start, a.lr_end = 2e-5, 1e-6
    target = cfg["sync_tokens_per_rank"]
    panel_seconds = 30.
    panel = 0
    while exposures < target and time.monotonic()+max(90, panel_seconds*1.5) < deadline:
        i = panel % 24
        train = data["train"][:]
        random.Random(a.seed + panel + 100*k).shuffle(train)
        before = time.monotonic()
        # The quality gate must be relative to the *forced model*, not teacher:
        # otherwise no recovery is possible when baseline compression is lossy.
        current = sync(teacher, student, train, data["validation"], current, current,
                       a, rows, only_indices={i})
        exposures += a.sync_steps*a.context
        panel += 1
        panel_seconds = time.monotonic()-before
        write_json(out/"sync-live.json", {"panels":panel,"sync_token_exposures":exposures,
            "screen":current,"accepted_panels":sum(r["status"]=="passed" for r in rows),
            "seconds":time.monotonic()-started})
        if panel % 24 == 0 or exposures >= target:
            save_patch(student, cfg["meta"], patch)
            report()
        print(f"K{k} panel {panel} | PPL {current['perplexity']:.3f} | "
              f"sync tokens {exposures:,}/{target:,} | "
              f"budget ETA {max(0, deadline-time.monotonic()):.0f}s", flush=True)
    audit = safe_audit(student, data["validation"], a)
    save_patch(student, cfg["meta"], patch)
    report()
    print(f"K{k}: saved 24/24 compressed FFNs, PPL={current['perplexity']:.3f}",flush=True)


def confirm(cfg, out, patch):
    a = settings(cfg, out)
    data = torch.load(out/"windows.pt",weights_only=True)
    teacher, student, _ = pair(cfg)
    load_patch(student, patch, cfg["meta"]["revision"])
    tr = heldout(teacher,data["test"],a.device,a.keep)
    st = heldout(student,data["test"],a.device,a.keep)
    audit = safe_audit(student,data["test"],a)
    ts, ss = speed(teacher,data["test"],a),speed(student,data["test"],a)
    write_json(out/"independent.json",{"teacher_lm":tr,"candidate_lm":st,
        "teacher_speed":ts,"candidate_speed":ss,"speedup":ss["tokens_per_second"]/ts["tokens_per_second"],
        "cache":audit,"ppl_passed":relative_gate(tr,st,1.05),
        "repeat_stable":ts["repeat_stable"] and ss["repeat_stable"]})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=["prepare","local","sync","confirm"])
    p.add_argument("--config",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--rank",type=int,choices=[4,6,7])
    p.add_argument("--layers",nargs="*",type=int)
    p.add_argument("--deadline",type=float,default=0.)
    p.add_argument("--patch",type=Path)
    p.add_argument("--threads",type=int,default=4)
    a = p.parse_args()
    cfg=read(a.config)
    torch.set_num_threads(a.threads)
    torch.manual_seed(cfg["seed"])
    if a.phase=="prepare":
        prepare(cfg,a.output)
        return
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    set_precision()
    if a.phase=="local": local(cfg,a.output,a.rank,a.layers)
    elif a.phase=="sync": synchronize(cfg,a.output,a.rank,a.deadline)
    else: confirm(cfg,a.output,a.patch)


if __name__=="__main__":
    main()
