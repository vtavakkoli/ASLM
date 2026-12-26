#!/usr/bin/env python3
"""Summarize V0.8 paired and independent baseline measurements."""
import argparse
import json
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__)
p.add_argument("run",type=Path)
a=p.parse_args()
status=a.run/"status.json"
if status.exists():
    d=json.loads(status.read_text());print(f"Finished {d['finished']}/{d['total']} | elapsed {d['elapsed_seconds']:.0f}s")
    for n,v in d["jobs"].items(): print(f"{n:24} {v['status']}")
for file in sorted(a.run.glob("*.json")):
    d=json.loads(file.read_text())
    if d.get("version")!="0.8":
        continue
    s=d.get("summary")
    if not s:
        if d["status"]=="completed" and "dense" in d:
            x=d["dense"];print(f"{file.stem:24} reference {x['tps']:.1f} tok/s | PPL {x['lm']['perplexity']:.2f} | "+", ".join(f"{n} {v['accuracy']:.1%}" for n,v in x["tasks"].items()))
        else:
            print(f"{file.stem:24} {d.get('status','pending')} {d.get('distillation_latest',{})}")
        continue
    st=d["storage"]
    print(f"{file.stem:24} {s['baseline']['tps']:.1f}->{s['aslm']['tps']:.1f} tok/s ({s['speedup']:.3f}x) | "
          f"PPL {s['baseline']['lm']['perplexity']:.2f}->{s['aslm']['lm']['perplexity']:.2f} | "
          f"exact {s['generation_exact_rate']:.1%} | K {st['mean_k_weighted']:.1f} | "
          f"cache {st['expanded_cache_bytes']/1e6:.1f} MB | "
          +", ".join(f"{n}: {v['baseline_accuracy']:.1%}->{v['aslm_accuracy']:.1%}" for n,v in s["task_comparison"].items()))
