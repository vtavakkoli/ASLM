#!/usr/bin/env python3
"""Compact campaign progress / independent Fast-50 result table."""
import argparse,json
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("run");a=p.parse_args()
    root=Path(a.run);path=root/"status.json"
    if not path.exists():print("Waiting for GPU / model loading");return
    s=json.loads(path.read_text())
    print(f"V14 | {s['status']} | stage: {s.get('stage','-')}")
    if s.get("error"):print(s["error"])
    for k,v in s.get("stages",{}).items():
        metric=v.get("metric",{});ppl=metric.get("perplexity")
        print(f"{k:24s} {v['status']:10s}"+(f" PPL {ppl:.3f}" if ppl is not None else ""))
    print("Accepted replacements:",len(s.get("accepted_replacements",[])))
    if (root/"summary.json").exists():
        d=json.loads((root/"summary.json").read_text())
        print("\nIndependent Fast-50 (matched raw protocol, %)")
        print(f"{'Benchmark':18s} {'Qwen':>8s} {'ASLM':>8s} {'Delta':>8s}")
        for k,r in d["independent_quality"]["benchmarks"].items():
            print(f"{k:18s} {r['teacher']*100:7.1f}% {r['candidate']*100:7.1f}% {r['delta']*100:+7.1f}")
        print(f"GPU: {d['teacher_speed']['tokens_per_second']:.2f} -> {d['candidate_speed']['tokens_per_second']:.2f} tok/s ({d['speedup']:.3f}x)")
        print(f"Independent PPL: {d['teacher_lm']['perplexity']:.3f} -> {d['candidate_lm']['perplexity']:.3f}")
        print("Quality preserving speed claim eligible:",d["eligible_for_quality_preserving_speed_claim"])
        print("2x achieved:",d["two_x_achieved"])

if __name__=="__main__":main()
