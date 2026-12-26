#!/usr/bin/env python3
"""Read private run numerical JSON reports and display experiment progress."""
import argparse
import json
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__)
p.add_argument("run",type=Path)
a=p.parse_args()
status=a.run/"status.json"
if status.exists():
    d=json.loads(status.read_text());print(f"Finished {d['finished']}/{d['total']} | elapsed {d['elapsed_seconds']:.0f}s")
    for n,v in d["jobs"].items(): print(f"{n:26} {v['status']}")
for file in sorted(a.run.glob("*.json")):
    d=json.loads(file.read_text())
    if d.get("version")!="0.9":
        continue
    s=d.get("summary")
    if s:
        b=s["baseline"];c=s["aslm"]
        peak=(1-c["peak_cuda_bytes"]/b["peak_cuda_bytes"])*100 if b["peak_cuda_bytes"] else float("nan")
        prof=(d.get("candidate_profile") or {}).get("budget") or {}
        print(f"{file.stem:26} {s['speedup']:.3f}x | {c['tps']:.1f} tok/s | PPL {b['lm']['perplexity']:.2f}->{c['lm']['perplexity']:.2f} | peak reduction {peak:.1f}% | K_eff {prof.get('mean_effective_k','n/a')} | "
              +", ".join(f"{n}: {v['baseline_accuracy']:.0%}->{v['aslm_accuracy']:.0%}" for n,v in s["task_comparison"].items()))
    elif d.get("status")=="completed":
        print(f"{file.stem:26} reference | {d['reference']['tps']:.1f} tok/s")
    else:
        latest=d.get("dense_train_latest",{}) if d.get("status")=="training_scratch_dense" else d.get("train_latest",{})
        print(f"{file.stem:26} {d.get('status','pending')} step={latest.get('step','-')} ETA={latest.get('eta_seconds',0):.0f}s")
