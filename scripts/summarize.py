#!/usr/bin/env python3
"""Print quality and throughput with no cross-model exactness claim."""
import argparse
import json
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("run")
a = p.parse_args()
run = Path(a.run)
status = run/"status.json"
if status.exists():
    d = json.loads(status.read_text())
    print(f"Finished {d['finished']}/{d['total']} | elapsed {d['elapsed_seconds']:.0f}s")
    for name, info in d["jobs"].items():
        print(f"{name:28} {info['status']:8} GPU {info.get('gpu','-')} {info.get('phase','')}")
print()
for path in sorted(run.glob("*.json")):
    d = json.loads(path.read_text())
    if "summary" not in d:
        continue
    s, q = d["summary"], d["packed"]
    print(f"{path.stem:28} {s['completed']}/{s['expected']} | PPL {q['perplexity']:.3f} | Acc {q['accuracy']:.2%} | "
          f"greedy {s['greedy_tps']:.1f} tok/s | spec {s['speculative_tps']:.1f} tok/s | "
          f"{s['speedup']:.3f}x | exact {s['all_exact']} | accept {s['acceptance']:.2%}")

print("\nCross-model comparison, matched seed and corpus (NOT token exactness):")
reports = {}
for path in sorted(run.glob("*.json")):
    d = json.loads(path.read_text())
    if "summary" in d and d["summary"]["completed"] == d["summary"]["expected"]:
        reports[path.stem] = d
for name, d in reports.items():
    parts = name.split("-")
    if len(parts) != 3 or parts[0] == "dense":
        continue
    base = reports.get(f"dense-{parts[1]}-eval")
    if base and base["data"] == d["data"] and base["config"]["context"] == d["config"]["context"]:
        b, q = base["summary"], d["summary"]
        print(f"{name:28} greedy vs dense {q['greedy_tps']/b['greedy_tps']:.3f}x | "
              f"spec vs dense greedy {q['speculative_tps']/b['greedy_tps']:.3f}x | "
              f"delta PPL {d['packed']['perplexity']-base['packed']['perplexity']:+.3f} | "
              f"delta Acc {d['packed']['accuracy']-base['packed']['accuracy']:+.2%}")
