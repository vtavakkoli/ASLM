#!/usr/bin/env python3
"""Show running/completed SmolLM2 reports and quality/speed trade-offs."""
import argparse
import json
from pathlib import Path

p=argparse.ArgumentParser(description=__doc__)
p.add_argument("run",type=Path)
a=p.parse_args()
status=a.run/"status.json"
if status.exists():
    d=json.loads(status.read_text())
    print(f"Finished {d['finished']}/{d['total']} | elapsed {d['elapsed_seconds']:.0f}s")
    for k,v in d["jobs"].items():
        print(f"{k:16} {v['status']}")
for file in sorted(a.run.glob("*.json")):
    d=json.loads(file.read_text())
    if "recipe" not in d:
        continue
    s=d.get("summary")
    if s and "baseline_choice_accuracy" in s:
        print(f"{file.stem:16} {s['completed']}/{s['expected']} | choice accuracy {s['baseline_choice_accuracy']:.1%} -> {s['aslm_choice_accuracy']:.1%} | regressions {s['choice_regressions']} | choice agreement {s['choice_agreement']:.1%}")
        continue
    if not s:
        print(f"{file.stem:16} {d.get('status','pending')} dense {d.get('baseline_completed',0)}/{d['evaluation']['limit']}")
        continue
    storage=d.get("storage",{})
    print(f"{file.stem:16} {s['completed']}/{s['expected']} | "
          f"Dense {s['baseline_accuracy']:.1%} ASLM {s['aslm_accuracy']:.1%} | "
          f"regressions {s['regressions']} | exact {s['generation_exact_rate']:.1%} | "
          f"answer NLL delta {s['answer_nll_delta']:+.3f} | "
          f"{s['baseline_tps']:.1f} -> {s['aslm_tps']:.1f} tok/s ({s['speedup']:.3f}x) | "
          f"energy {storage.get('retained_energy',0):.1%} | packed {storage.get('projection_storage_ratio',0):.2f}x")
