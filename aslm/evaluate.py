"""Held-out quality, packed runtime accounting, kernel latency and token audit."""
import argparse
import json
from pathlib import Path
import statistics
import time
import numpy as np
import torch
from .config import Config
from .model import ASLM
from .train import metadata, stream, score
from .decode import generate
from . import gpu


def sync(device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize(device)


def timed(fn, device):
    sync(device)
    start = time.perf_counter()
    result = fn()
    sync(device)
    return result, time.perf_counter() - start


def write_report(path, result):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False))
    tmp.replace(path)


def load_model(checkpoint, device):
    cp = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = ASLM(Config(**cp["config"]))
    model.load_state_dict(cp["state"])
    return cp, model.to(device).eval()


@torch.inference_mode()
def kernel_profile(model, device, repeats):
    layers = model.spectral_layers()
    if not layers:
        return None
    layer = layers[0]
    x = torch.randn(1, layer.n, device=device)
    layer._compute(x, layer.capacity)
    _, times = None, []
    for _ in range(repeats):
        _, dt = timed(lambda: layer._compute(x, layer.capacity), device)
        times.append(dt)
    # Compare against a separately constructed dense matrix in spectral coordinates.
    idx = layer.packed_indices.long()
    s = torch.zeros((*idx.shape[:-1], layer.tile ** 2), device=device)
    s.scatter_(-1, idx, layer.packed_values.float() * layer.scales[..., None])
    w = layer._matrix(s)
    dense = lambda: torch.nn.functional.linear(x, w)
    expected = dense()
    actual = layer._compute(x, layer.capacity)
    times_dense = [timed(dense, device)[1] for _ in range(repeats)]
    original = layer.backend
    comparison = {}
    candidates = ["coo", "csr"] + (["triton"] if x.is_cuda and gpu.available() and layer.packed_values.dtype == torch.int8 else [])
    for backend in candidates:
        layer.backend = backend
        try:
            candidate = layer._compute(x, layer.capacity)
            sync(device)
            comparison[backend] = {"median_ms": statistics.median(timed(lambda: layer._compute(x, layer.capacity), device)[1] for _ in range(repeats))*1000,
                                   "max_abs_error": (expected-candidate).abs().max().item(),
                                   "within_tolerance": torch.allclose(expected,candidate,atol=1e-4,rtol=1e-4)}
        except (RuntimeError, NotImplementedError) as exc:
            if isinstance(exc, torch.cuda.OutOfMemoryError):
                raise
            comparison[backend] = {"error": str(exc)}
        finally:
            if backend != original:
                layer._cache.pop((backend,layer.capacity),None)
            layer.backend = original
    return {"backend": layer.backend, "backend_comparison": comparison, "shape": [layer.m, layer.n],
            "max_abs_error": (expected-actual).abs().max().item(),
            "within_tolerance": torch.allclose(expected, actual, atol=1e-4, rtol=1e-4),
            "sparse_ms": statistics.median(times)*1000,
            "dense_ms": statistics.median(times_dense)*1000,
            "note": "one spectral-coordinate layer, batch 1, warm cached storage"}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--backend", choices=("auto", "coo", "csr", "triton"), default="auto")
    p.add_argument("--epsilon", type=float, default=None)
    p.add_argument("--no-quantize", action="store_true")
    p.add_argument("--windows", type=int, default=50)
    p.add_argument("--prompts", type=int, default=5)
    p.add_argument("--tokens", type=int, default=32)
    p.add_argument("--width", type=int, default=4)
    p.add_argument("--confidence", type=float, default=0.)
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--seed", type=int, default=999)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    if min(a.windows, a.prompts, a.tokens, a.width, a.repeats) < 1 or not 0 <= a.confidence <= 1:
        p.error("positive counts and confidence in [0,1] required")
    torch.set_float32_matmul_precision("highest")
    cp, model = load_model(a.checkpoint, a.device)
    meta = metadata(a.data)
    if cp["data"] != meta:
        raise ValueError("checkpoint and evaluation corpus metadata differ")
    data = stream(a.data, "test")
    cfg = model.cfg
    if a.tokens >= cfg.context:
        p.error("generation tokens must be shorter than model context")
    model.set_tier(False)
    result = {"config": cp["config"], "data": meta, "args": vars(a),
              "trainable_parameters": sum(t.numel() for t in model.parameters()),
              "training_tensor_bytes": sum(t.numel()*t.element_size() for t in model.state_dict().values()),
              "unpacked": score(model, data, cfg.context, a.windows, 1, a.seed, a.device)}
    model.freeze(a.backend, a.epsilon, not a.no_quantize)
    result["packed"] = score(model, data, cfg.context, a.windows, 1, a.seed, a.device)
    result["quality_delta"] = {name: result["packed"][name]-result["unpacked"][name]
                               for name in ("nll", "perplexity", "accuracy")}
    result["kernel"] = kernel_profile(model, a.device, 10)
    rows = []
    rng = np.random.default_rng(a.seed+1)
    prompt_len = min(32, cfg.context-a.tokens)
    start = time.perf_counter()
    gpu_peak = None
    if a.device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(a.device)
    for index in range(a.prompts):
        offset = int(rng.integers(0, len(data)-prompt_len+1))
        prompt = torch.tensor(np.asarray(data[offset:offset+prompt_len], dtype=np.int64),
                              device=a.device)[None, :]
        kwargs = dict(tokens=a.tokens, eos=meta["eos_id"])
        # Warm both paths; measure the entire prefill + decoding, no training cost.
        generate(model, prompt, width=1, **kwargs)
        generate(model, prompt, width=a.width, confidence=a.confidence, **kwargs)
        pair = None
        base_times, spec_times = [], []
        all_exact = True
        for rep in range(a.repeats):
            runs = {}
            widths = (1, a.width) if rep % 2 == 0 else (a.width, 1)
            for w in widths:
                runs[w] = timed(lambda: generate(model, prompt, width=w, confidence=a.confidence, **kwargs), a.device)
            baseline, bt = runs[1]
            speculative, st = runs[a.width]
            all_exact = all_exact and baseline.tokens == speculative.tokens
            base_times.append(bt)
            spec_times.append(st)
            pair = baseline, speculative
        baseline, speculative = pair
        rows.append({"prompt_offset": offset, "exact": all_exact,
                     "greedy_tokens": baseline.tokens, "speculative_tokens": speculative.tokens,
                     "baseline_seconds": statistics.median(base_times), "speculative_seconds": statistics.median(spec_times),
                     "baseline_calls": baseline.calls, "speculative_calls": speculative.calls,
                     "proposed": speculative.proposed, "accepted": speculative.accepted})
        bt = sum(r["baseline_seconds"] for r in rows)
        st = sum(r["speculative_seconds"] for r in rows)
        exact = all(r["exact"] for r in rows)
        print(f"Eval {index+1}/{a.prompts} exact={exact} speedup={bt/st:.3f}x ETA={(time.perf_counter()-start)/(index+1)*(a.prompts-index-1):.0f}s", flush=True)
        result["generation"] = rows
        result["summary"] = {"completed": len(rows), "expected": a.prompts,
                             "all_exact": exact, "speedup": bt/st,
                             "greedy_tps": sum(len(r["greedy_tokens"]) for r in rows)/bt,
                             "speculative_tps": sum(len(r["speculative_tokens"]) for r in rows)/st,
                             "proposed": sum(r["proposed"] for r in rows),
                             "accepted": sum(r["accepted"] for r in rows),
                             "baseline_calls": sum(r["baseline_calls"] for r in rows),
                             "speculative_calls": sum(r["speculative_calls"] for r in rows),
                             "eligible_for_speedup_claim": exact and len(rows)==a.prompts and a.width>1 and sum(r["accepted"] for r in rows)>0 and (result["kernel"] is None or result["kernel"]["within_tolerance"])}
        result["summary"]["acceptance"] = result["summary"]["accepted"]/max(1,result["summary"]["proposed"])
        if a.device.startswith("cuda"):
            gpu_peak = torch.cuda.max_memory_allocated(a.device)
        result["peak_cuda_bytes"] = gpu_peak
        result["spectral_storage"] = {k: sum(m.runtime_bytes()[k] for m in model.spectral_layers())
                                       for k in ("stored_bytes", "expanded_cache_bytes")}
        counts = {}
        for m in model.spectral_layers():
            for k, n in m.stats.items():
                counts[k] = counts.get(k, 0) + n
        result["tier_counts_including_warmup_and_quality"] = counts
        write_report(a.output, result)
    print(json.dumps(result["summary"], indent=2), flush=True)
    if not result["summary"]["all_exact"]:
        raise SystemExit("Exactness audit failed: do not claim speculative speedup")
    if result["kernel"] and not result["kernel"]["within_tolerance"]:
        raise SystemExit("Packed kernel error tolerance exceeded")


if __name__ == "__main__":
    main()
