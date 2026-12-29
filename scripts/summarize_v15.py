#!/usr/bin/env python3
"""Read incremental V15 status, rank allocation, quality and GPU comparisons."""
import argparse
import json
from pathlib import Path
from collections import Counter

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("run",type=Path);a=p.parse_args()
    file=a.run/"status.json"
    if not file.exists():
        print("Waiting for status.json (GPU reservation/model loading)");return
    s=json.loads(file.read_text())
    print(f"V15 | {s['status']} | stage: {s.get('stage','-')}")
    if s.get("error"):print(s["error"])
    for k,v in s.get("stages",{}).items():
        m=v.get("metric",{});print(f"{k:26s} {v['status']:18s}"+(f" PPL {m['perplexity']:.3f}" if m else ""))
    rows={}
    for r in s.get("layers",[]):
        if r["status"]!="running":rows[r["layer"]]=r
    ranks=Counter(r["k"] for r in rows.values() if r["status"] in ("passed","retained_existing"))
    print(f"Layers screened: {len(rows)}/24 | compressed: {sum(ranks.values())}/24 | rank allocation: {dict(sorted(ranks.items()))} | dense retained: {sum(r['status']=='dense_restored' for r in rows.values())}")
    if (a.run/"summary.json").exists():
        d=json.loads((a.run/"summary.json").read_text())
        print(f"Parameters: {d['teacher_parameters']:,} -> {d['candidate_parameters']:,}")
        print(f"GPU: {d['teacher_speed']['tokens_per_second']:.2f} -> {d['candidate_speed']['tokens_per_second']:.2f} tok/s ({d['speedup']:.3f}x)")
        print(f"Independent PPL: {d['teacher_lm']['perplexity']:.3f} -> {d['candidate_lm']['perplexity']:.3f}")
        for name,c in d["quality"].items():
            print(f"\n{name}: {'passed' if c['passed'] else 'not qualified'}")
            if c.get("error"):print(c["error"])
            print(f"{'Benchmark':18s} {'Qwen':>8s} {'ASLM':>8s} {'Delta':>8s} {'N':>5s}")
            for bench,r in c.get("benchmarks",{}).items():
                print(f"{bench:18s} {r['teacher']:8.1%} {r['candidate']:8.1%} {100*r['delta']:+7.1f}pp {r['samples']:5d}")
        print("Quality preserving speed claim eligible:",d["quality_preserving_speed_claim"])
        print("2x achieved:",d["two_x_achieved"])

if __name__=="__main__":main()
