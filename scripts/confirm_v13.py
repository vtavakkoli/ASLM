#!/usr/bin/env python3
"""Check two independent, non-regressing CUDA optimization screens."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from aslm.v13_protocol import write_json

def confirm(a,b,engine):
    rows=[json.loads((Path(r)/(engine+"-speed.json")).read_text()) for r in (a,b)]
    x,y=rows;reasons=[]
    for r in rows:
        if r.get("status")!="completed" or not r.get("comparison",{}).get("eligible_for_confirmation"):
            reasons.append("screen not exact, profitable and quality-preserving")
    for k in ("checkpoint_id","engine","gpu"):
        if x.get(k)!=y.get(k):reasons.append(f"{k} mismatch")
    if not x.get("manifest_id") or x.get("manifest_id")==y.get("manifest_id"):reasons.append("independent quality manifest required")
    if y.get("excluded_manifest_id")!=x.get("manifest_id"):reasons.append("confirmation manifest must exclude first-screen questions")
    xp,yp=x.get("protocol",{}),y.get("protocol",{})
    if not xp.get("prompts_sha256") or xp.get("prompts_sha256")==yp.get("prompts_sha256"):reasons.append("independent decode prompts required")
    for k in ("dtype","new_tokens","mode"):
        if xp.get(k)!=yp.get(k):reasons.append(f"{k} mismatch")
    speeds=[r.get("comparison",{}).get("speedup") for r in rows]
    return {"engine":engine,"passed":not reasons,"eligible_for_speedup_claim":not reasons,
            "screen_speedups":speeds,"conservative_speedup":min(speeds) if not reasons else None,
            "reasons":reasons,"scope":"two independent matched GPU screens; not a general model-quality or hardware guarantee"}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("screen");p.add_argument("confirmation")
    p.add_argument("--engine",required=True);p.add_argument("--output",required=True);a=p.parse_args()
    result=confirm(a.screen,a.confirmation,a.engine);write_json(a.output,result);print(json.dumps(result,indent=2))
    return int(not result["passed"])
if __name__=="__main__":raise SystemExit(main())
