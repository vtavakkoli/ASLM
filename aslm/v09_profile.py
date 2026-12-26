"""Opt-in CUDA-event attribution and PyTorch kernel profiler, outside timed tests."""
from contextlib import contextmanager
import time
import torch

_ACTIVE = None


@contextmanager
def stage(name, device):
    active = _ACTIVE
    if active is None:
        yield
        return
    cuda = torch.device(device).type == "cuda"
    start = torch.cuda.Event(enable_timing=True) if cuda else time.perf_counter()
    if cuda:
        start.record()
    with torch.profiler.record_function("ASLM09::" + name):
        yield
    if cuda:
        end = torch.cuda.Event(enable_timing=True)
        end.record()
    else:
        end = time.perf_counter()
    active.append((name, start, end, cuda))


def profile_decode(model, prompt, args, label):
    """Warm then profile the real cached decode path; event collection is separate."""
    global _ACTIVE
    from .v08_benchmark import decode
    from .v09 import ColumnLinear, budget_statistics
    from types import SimpleNamespace
    tok = SimpleNamespace(pad_token_id=model.config.pad_token_id, eos_token_id=model.config.eos_token_id)
    if tok.pad_token_id is None and tok.eos_token_id is None:
        tok.pad_token_id = 0
    tokens = max(1, args.profile_tokens)
    decode(model,tok,prompt,min(tokens,2),1,args.device)
    layers = [m for m in model.modules() if isinstance(m,ColumnLinear) and m.progressive_tol is not None]
    for m in layers:
        m.collect_budget = True
        m.budget_counts = None
    data = []
    _ACTIVE = data
    try:
        timing = decode(model,tok,prompt,tokens,1,args.device)
    finally:
        _ACTIVE = None
        for m in layers:
            m.collect_budget = False
    if str(args.device).startswith("cuda"):
        torch.cuda.synchronize(args.device)
    events = {}
    for name,start,end,cuda in data:
        ms = start.elapsed_time(end) if cuda else (end-start)*1000
        row = events.setdefault(name,{"calls":0,"total_ms":0.})
        row["calls"] += 1
        row["total_ms"] += ms
    for row in events.values():
        row["mean_ms"] = row["total_ms"]/row["calls"]
    report = {"label":label,"device_type":torch.device(args.device).type,
              "profiled_decode_tokens":tokens,"instrumented_seconds":timing["seconds"],
              "stages":events,"budget":budget_statistics(model)}
    activities=[torch.profiler.ProfilerActivity.CPU]
    if str(args.device).startswith("cuda"):
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    try:
        with torch.profiler.profile(activities=activities,record_shapes=False,with_stack=False) as p:
            decode(model,tok,prompt,tokens,1,args.device)
        rows=[]
        for e in p.key_averages():
            device_us=getattr(e,"self_device_time_total",getattr(e,"self_cuda_time_total",0.))
            # Kernel/operator name only; no trace paths or prompts.
            rows.append({"op":e.key,"count":e.count,"self_cpu_ms":e.self_cpu_time_total/1000,
                         "self_device_ms":device_us/1000})
        report["top_ops"]=sorted(rows,key=lambda x:max(x["self_device_ms"],x["self_cpu_ms"]),reverse=True)[:30]
        report["profiler_status"]="completed"
    except Exception as exc:
        report["profiler_status"]="unavailable:"+type(exc).__name__
    return report
