#!/usr/bin/env python3
"""Pair V0.11 execution modes and native architectures; no cross-precision claims."""
import argparse
from collections import defaultdict,Counter
import json
from pathlib import Path
import statistics as st


def acc(d):return st.mean(t["accuracy"] for t in d["full"]["tasks"].values())


def timing_context(d):
    m=d.get("measurement_context",{})
    return (m.get("mode","standard"),m.get("workers",1))


def protocol(d):
    e=d["evaluation"];t=d["train_protocol"]
    return (d["model"],d["actual_tokens"],t.get("seed"),d.get("train_data_sha256"),
            tuple(t.get(x) if x!="milestones" else tuple(t.get(x,[])) for x in
                  ("tokens","milestones","context","batch","data_seed","precision","corpus","lr","tiny","k")),
            tuple(e.get(x) for x in ("device","dtype","threads","suite","corpus","limit","windows","context",
                  "prompts","prompt_tokens","tokens","repeats","eval_seed","fold","test_data_sha256","task_data_sha256")),timing_context(d))


def identity(d):
    return (d.get("architecture","v10-native"),d["variant"],d.get("backend","reference"),d.get("delta_backend","torch"))


def metrics(d,b,kind):
    r,s=d["full"],b["full"];e=d["evaluation"]
    speed=r["tps"]/s["tps"];ppl=r["lm"]["perplexity"]/s["lm"]["perplexity"];delta=acc(d)-acc(b)
    exact=r.get("decode_sha256") is not None and r.get("decode_sha256")==s.get("decode_sha256")
    stable=r["all_repeats_stable"] and s["all_repeats_stable"]
    # Predeclared pilot tolerances. An INT8 claim explicitly allows changes;
    # all other same-checkpoint speed claims require exact sampled decode.
    checked=kind=="same-checkpoint"
    quant=d.get("backend")=="int8"
    quality=bool(stable and (ppl<=1.05 and delta>=-.02-1e-9 if quant else
                     exact and abs(ppl-1)<=.01 and abs(delta)<=.01+1e-9)) if checked else None
    return {"kind":kind,"model":d["model"],"architecture":identity(d)[0],"variant":d["variant"],
            "backend":identity(d)[2],"delta_backend":identity(d)[3],"reference_architecture":identity(b)[0],
            "reference_variant":b["variant"],"reference_backend":identity(b)[2],"reference_delta_backend":identity(b)[3],
            "seed":d["train_protocol"]["seed"],"tokens":d["actual_tokens"],"device":e["device"],"dtype":e["dtype"],
            "threads":e["threads"],"fold":e["fold"],"suite":e["suite"],"limit":e["limit"],
            "windows":e["windows"],"context":e["context"],"decode_tokens":e["tokens"],"timing_context":timing_context(d)[0],
            "screen_workers":timing_context(d)[1],
            "speedup":speed,"ppl_ratio":ppl,"accuracy_delta":delta,"exact_decode":exact,"stable":stable,
            "quality_gate":quality,"model_tps":r["tps"],"reference_tps":s["tps"]}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("runs",nargs="+");p.add_argument("--output")
    a=p.parse_args();docs=[];seen=set()
    for path in a.runs:
        root=Path(path)
        if not root.is_dir():p.error(f"not a run directory: {root}")
        status=root/"status.json"
        if status.exists():
            s=json.loads(status.read_text());c=Counter(j["status"] for j in s["jobs"].values())
            print(f"{root.name}: {s['finished']}/{s['total']} jobs | "+", ".join(f"{k}={v}" for k,v in c.items()))
            if s.get("cpu_workers",1)>1:
                running=[j for j in s["jobs"].values() if j["status"]=="running" and j.get("cpu_affinity")]
                print(f"CPU screening: {len(running)}/{s['cpu_workers']} workers active | "
                      f"{sum(len(j['cpu_affinity']) for j in running)} pinned physical cores")
            for n,j in s["jobs"].items():
                if j["status"] in ("failed","blocked"):print(f"{j['status'].upper()} {n}: {j.get('reason','see job log')}")
        for f in sorted(root.glob("*.json")):
            try:d=json.loads(f.read_text())
            except (OSError,json.JSONDecodeError):continue
            if "checks" in d:print(f"Audit {d['device']}: {d['checks']-d['failed']}/{d['checks']} passed")
            if "evaluation" not in d or d.get("status")!="completed":continue
            if d.get("version")=="0.10":
                d={**d,"architecture":"v10-native","backend":"reference","delta_backend":"torch"}
            if d.get("version") not in ("0.10","0.11"):continue
            key=(protocol(d),identity(d))
            if key in seen:raise ValueError("duplicate benchmark protocol; do not aggregate overlapping runs")
            seen.add(key);docs.append(d)
    if not docs:print("No completed evaluations");return
    grouped=defaultdict(dict)
    print("\nPer-checkpoint (accuracy / perplexity / decode tok/s)")
    for d in docs:
        e=d["evaluation"];r=d["full"];i=identity(d)
        grouped[protocol(d)][i]=d
        print(f"{d['model']} {i[1]} {i[2]}/{i[3]} {d['actual_tokens']:,} seed={d['train_protocol'].get('seed')} "
              f"{e['device']}:{e['threads']} {e['dtype']} fold{e['fold']} | {acc(d):.2%} | {r['lm']['perplexity']:.2f} | {r['tps']:.2f}"+(" | parallel screening" if timing_context(d)[0]!="standard" else ""))
    pairs=[]
    for group in grouped.values():
        for i,d in group.items():
            arch,v,mode,delta=i
            ref=group.get((arch,v,"reference","torch"))
            if ref is not None and d is not ref:pairs.append(metrics(d,ref,"same-checkpoint"))
            if v in ("delta-spectral","native-fixed"):
                controls=("delta-dense-matched","delta-dense-full") if v=="delta-spectral" else ("dense-matched","dense-full")
                for c in controls:
                    b=group.get((arch,c,mode,delta))
                    if b is None and mode not in ("reference","int8"):b=group.get((arch,c,"reference",delta))
                    if b is not None:pairs.append(metrics(d,b,"architecture"))
            if v=="delta-spectral" and mode=="reference" and delta=="torch":
                b=group.get(("v10-native","native-fixed","reference","torch"))
                if b is not None:pairs.append(metrics(d,b,"architecture"))
    keys=("kind","model","architecture","variant","backend","delta_backend","reference_architecture","reference_variant",
          "reference_backend","reference_delta_backend","tokens","device","dtype","threads","fold","suite","limit","windows","context","decode_tokens",
          "timing_context","screen_workers")
    grouped_pairs=defaultdict(list)
    for x in pairs:grouped_pairs[tuple(x[k] for k in keys)].append(x)
    results=[]
    print("\nPaired comparisons (all matched seeds)")
    for key,rows in sorted(grouped_pairs.items(),key=lambda x:str(x[0])):
        x=dict(zip(keys,key));n=len(set(r["seed"] for r in rows));x["paired_seeds"]=n
        x.update({f"{k}_mean":st.mean(r[k] for r in rows) for k in ("speedup","ppl_ratio","accuracy_delta")})
        x["speedup_stdev"]=st.stdev(r["speedup"] for r in rows) if len(rows)>1 else None
        x["all_exact_decode"]=all(r["exact_decode"] for r in rows)
        x["all_quality_pass"]=all(r["quality_gate"] is True for r in rows) if x["kind"]=="same-checkpoint" else None
        x["independent_speedup_confirmed"]=bool(x["kind"]=="same-checkpoint" and n>=2 and x["fold"]>=2 and
            x["all_quality_pass"] and x["timing_context"]=="standard" and all(r["speedup"]>1 for r in rows))
        x["two_x_confirmed"]=bool(x["independent_speedup_confirmed"] and all(r["speedup"]>=2 for r in rows))
        results.append(x)
        print(f"{x['kind']} {x['variant']} {x['backend']}/{x['delta_backend']} vs "
              f"{x['reference_variant']} {x['reference_backend']}/{x['reference_delta_backend']} | "
              f"{x['tokens']:,} {x['device']}:{x['threads']} {x['dtype']} fold{x['fold']} n={n} | "
              f"{x['speedup_mean']:.3f}x | PPL ratio {x['ppl_ratio_mean']:.3f} | "
              f"Δacc {x['accuracy_delta_mean']:+.2%} | quality {x['all_quality_pass']} | confirmed {x['independent_speedup_confirmed']}"
              +(" | parallel screening" if x["timing_context"]!="standard" else ""))
    if a.output:Path(a.output).write_text(json.dumps({"completed_evaluations":len(docs),"pairs":pairs,"aggregation":results},indent=2))


if __name__=="__main__":main()
