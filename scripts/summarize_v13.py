#!/usr/bin/env python3
"""Compact report of standard FAST-50 quality, GPU throughput, and exactness."""
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from aslm.v13_protocol import CORE,QWEN_MODELS,QWEN_PUBLISHED

def main():
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("run");p.add_argument("--published",action="store_true")
    a=p.parse_args();run=Path(a.run)
    if (run/"status.json").exists():
        d=json.loads((run/"status.json").read_text())
        print(f"Jobs {d['finished']}/{d['total']} | elapsed {d['elapsed_seconds']/60:.1f} min")
        for n,j in d["jobs"].items():print(f"  {n:32s} {j['status']:18s} {j.get('phase','')} GPU {j.get('gpu','-')}")
    print("\nMatched standard benchmark subset (%, not published full scores)")
    print(f"{'Model / engine':37s} "+" ".join(f"{n:>12s}" for n in CORE))
    for f in sorted(run.glob("*.json")):
        d=json.loads(f.read_text())
        if "benchmarks" not in d or "engine" not in d:continue
        row=[]
        for n in CORE:
            b=d["benchmarks"].get(n,{})
            if b.get("status")!="completed":row.append("-");continue
            m=b["metrics"];key="prompt_level_strict_acc,none" if n=="IFEval" else "acc,none"
            if key not in m:
                keys=[k for k in m if k.startswith("prompt_level_strict_acc" if n=="IFEval" else "acc,")]
                key=keys[0] if keys else None
            row.append(f"{m[key]*100:.1f} ({b['samples']})" if key else "see JSON")
        print(f"{f.stem:37s} "+" ".join(f"{v:>12s}" for v in row))
    print("\nGPU optimization screen")
    for f in sorted(run.glob("*-speed.json")):
        d=json.loads(f.read_text());c=d.get("comparison",{})
        if d.get("status")=="quality_rejected":
            print(f"{f.stem:30s} QUALITY REJECTED ({len(d['quality_gate']['reasons'])} reasons)");continue
        if "tokens_per_second" not in d:continue
        print(f"{f.stem:30s} {d['tokens_per_second']:7.2f} tok/s | speedup={c.get('speedup',1):.3f}x | exact={c.get('exact','reference')} | confirmable={c.get('eligible_for_confirmation',False)}")
    if a.published:
        print("\nUser-supplied published Qwen full-suite scores (different protocol; NOT comparable directly)")
        print(" | ".join(QWEN_MODELS))
        for n,vals in QWEN_PUBLISHED.items(): print(n," | ".join(map(str,vals)))

if __name__=="__main__":main()
