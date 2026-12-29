#!/usr/bin/env python3
"""Report V16 progress without model imports."""
import argparse
import json
from pathlib import Path

p=argparse.ArgumentParser(description=__doc__)
p.add_argument("run",type=Path)
a=p.parse_args()
def read(f):return json.loads(f.read_text())
r=a.run
s=read(r/"status.json")
print(f"V16 | {s['status']} | stage: {s['stage']}")
print(f"Elapsed: {s['elapsed_seconds']/60:.1f} min | remaining budget: {s['remaining_seconds']/60:.1f} min")
for k in s["ranks"]:
    d=r/f"k{k}"
    n=len(list(d.glob("layer-*.json")))
    print(f"K{k}: {n}/24 locally fitted",end="")
    if (d/"rank.json").exists():
        m=read(d/"rank.json")
        if (d/"sync-live.json").exists():
            live=read(d/"sync-live.json");m={**m,**live,"sync_panels":live["panels"]}
        print(f" | PPL {m['screen']['perplexity']:.3f} ({m['screen']['perplexity']/m['baseline']['perplexity']:.3f}x) | "
              f"KD {m['sync_token_exposures']:,} input tokens | accepted {m['accepted_panels']}/{m['sync_panels']} panels",end="")
    print()
if (r/"summary.json").exists():
    m=read(r/"summary.json")
    print(f"Selected: K{m['selected']['rank']}, 24/24 compressed, {m['selected']['parameters']:,} parameters")
    print(f"Input-token exposures: local {m['local_token_exposures']:,} / global {m['sync_token_exposures']:,}")
    print("Global KD target reached:",m["sync_target_reached"])
    if m["independent"]:
        q=m["independent"];print(f"GPU: {q['teacher_speed']['tokens_per_second']:.2f} -> "
          f"{q['candidate_speed']['tokens_per_second']:.2f} tok/s ({q['speedup']:.3f}x)")
        print(f"Independent PPL: {q['teacher_lm']['perplexity']:.3f} -> {q['candidate_lm']['perplexity']:.3f}")
    if m["fast50"]:
        for name,q in m["fast50"]["benchmarks"].items():
            print(f"{name:15s} {q['teacher']:6.1%} -> {q['candidate']:6.1%} | N={q['samples']}")
    print("Fast500 not run; no final speed/quality claim.")
if s.get("error"):print(s["error"])
