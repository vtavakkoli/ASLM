#!/usr/bin/env python3
"""Read V0.10 reports; pair identical protocols and aggregate all seeds."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics


def avg(xs):
    return {"mean":statistics.mean(xs),"stdev":statistics.stdev(xs) if len(xs)>1 else None}


def accuracy(r):
    # Equal weight per task suite; individual accuracies are also preserved.
    return statistics.mean(x["accuracy"] for x in r["tasks"].values())


def protocol(d,platform=True):
    e=d["evaluation"]
    # Thread count need not match GPU against CPU; device-specific comparisons
    # retain it. Digest checks ensure identical language and task inputs.
    keys=("dtype","suite","corpus","limit","windows","context","prompts","prompt_tokens","tokens",
          "repeats","eval_seed","fold","test_data_sha256","task_data_sha256")
    return (d["model"],d["actual_tokens"],d["train_protocol"].get("seed"),d.get("train_data_sha256"),
            json.dumps(d["train_protocol"],sort_keys=True),tuple(e.get(k) for k in keys))+((
            e["device"],e["threads"]) if platform else ())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run")
    p.add_argument("--output")
    a=p.parse_args()
    run=Path(a.run)
    if not run.is_dir():
        p.error("run directory not found")
    status=run/"status.json"
    if status.exists():
        s=json.loads(status.read_text())
        states=defaultdict(int)
        for j in s["jobs"].values():states[j["status"]]+=1
        print(f"Jobs {s['finished']}/{s['total']} | "+", ".join(f"{n}: {v}" for n,v in sorted(states.items())))
        for n,j in s["jobs"].items():
            if j["status"] in ("failed","blocked"):print(f"{j['status'].upper()} {n}: {j.get('reason','see job log')}")
    docs=[]
    for f in sorted(run.glob("*.json")):
        try:d=json.loads(f.read_text())
        except (OSError,json.JSONDecodeError):continue
        if d.get("checks") is not None:
            print(f"Audit {d['device']}: {d['checks']-d['failed']}/{d['checks']} passed")
        if "evaluation" in d and d.get("status")=="completed":
            docs.append(d)
    if not docs:
        print("No completed V0.10 evaluation reports")
        return
    by_protocol=defaultdict(dict);by_model=defaultdict(list)
    for d in docs:
        key=protocol(d)
        # Pretrained models have no training K; same corpus and eval settings.
        if d["variant"] in by_protocol[key]:
            raise RuntimeError("duplicate evaluation protocol; use separate run directories")
        by_protocol[key][d["variant"]]=d
        by_model[(protocol(d,False),d["variant"],json.dumps(d["recipe"],sort_keys=True))].append(d)
    comparisons=[];cross=[]
    print("\nPer-checkpoint evaluation (mean task accuracy / held-out perplexity / decode tok/s)")
    for d in docs:
        e=d["evaluation"];r=d["full"];pc=d["parameter_counts"]
        print(f"{d['model']:4} {d['variant']:19} {d['actual_tokens']:10,} seed={d['train_protocol'].get('seed','-')} "
              f"{e['device']}:{e['threads']} {e['dtype']} fold{e['fold']} | {accuracy(r):7.2%} | {r['lm']['perplexity']:9.2f} | {r['tps']:8.2f} "
              f"| {'trainable' if 'trainable_parameters' in pc else 'source parameters'}={pc.get('trainable_parameters',pc.get('original_dense_parameters',0))/1e6:.2f}M")
        if "controller" in d:
            c=d["controller"];q=c["result"]
            print(f"  controller enabled={c['enabled']}  tier={q['controller_tier_fraction']['decode']:.2f} "
                  f"speed={c['speedup_vs_full']:.3f}x  PPL={q['lm']['perplexity']:.2f} sequence agreement={c['exact_sequence_rate_vs_full']:.1%}")
    for key,variants in by_protocol.items():
        for variant,d in variants.items():
            if variant not in ("native-learned","native-fixed","pretrained-spectral"):continue
            ref_names=("pretrained-dense",) if variant=="pretrained-spectral" else ("dense-matched","dense-full")
            for ref in ref_names:
                if ref not in variants:continue
                b=variants[ref]["full"];r=d["full"];e=d["evaluation"]
                comparisons.append({"model":d["model"],"variant":variant,"control":ref,
                   "tokens":d["actual_tokens"],"seed":d["train_protocol"].get("seed"),
                   "device":e["device"],"dtype":e["dtype"],"threads":e["threads"],"fold":e["fold"],
                   "speedup":r["tps"]/b["tps"],"accuracy_delta":accuracy(r)-accuracy(b),
                   "ppl_ratio":r["lm"]["perplexity"]/b["lm"]["perplexity"],
                   "storage_ratio":b["storage"]["model_tensor_bytes"]/r["storage"]["model_tensor_bytes"],
                   "stable":r["all_repeats_stable"] and b["all_repeats_stable"]})
    for _,rows in by_model.items():
        for c in (d for d in rows if d["evaluation"]["device"]=="cpu"):
            for g in (d for d in rows if d["evaluation"]["device"]=="cuda"):
                r=c["full"];s=g["full"];e=c["evaluation"]
                cross.append({"model":c["model"],"variant":c["variant"],"tokens":c["actual_tokens"],
                              "seed":c["train_protocol"].get("seed"),"dtype":e["dtype"],"fold":e["fold"],
                              "cpu_threads":e["threads"],"cpu_tps":r["tps"],"gpu_tps":s["tps"],
                              "cpu_over_gpu":r["tps"]/s["tps"],"exact_decode":r.get("decode_sha256")==s.get("decode_sha256"),
                              "accuracy_delta_cpu_minus_gpu":accuracy(r)-accuracy(s),
                              "ppl_ratio_cpu_over_gpu":r["lm"]["perplexity"]/s["lm"]["perplexity"]})
    groups=defaultdict(list)
    for x in comparisons:
        key=tuple(x[k] for k in ("model","variant","control","tokens","device","dtype","threads","fold"))
        groups[key].append(x)
    aggregate=[]
    print("\nMatched spectral / dense comparisons (all completed paired seeds)")
    fields=("model","variant","control","tokens","device","dtype","threads","fold")
    for key,rows in sorted(groups.items(),key=lambda x:str(x[0])):
        n=len(set(x["seed"] for x in rows if x["seed"] is not None))
        item={**dict(zip(fields,key)),"paired_seeds":n,"pairs":len(rows),
              "independent_multiseed":n>=2 and key[-1]>0 and key[3]>0,
              **{k:avg([x[k] for x in rows]) for k in ("speedup","accuracy_delta","ppl_ratio","storage_ratio")}}
        aggregate.append(item)
        print(f"{key[0]} {key[1]} vs {key[2]} {key[3]:,} {key[4]}:{key[6]} {key[5]} fold{key[7]} "
              f"| n={len(rows)} | {item['speedup']['mean']:.3f}x | Δacc {item['accuracy_delta']['mean']:+.2%} | PPL ratio {item['ppl_ratio']['mean']:.3f}x")
    print("\nCPU / GPU, same checkpoint and precision (>1 means CPU faster)")
    for x in cross:
        print(f"{x['model']} {x['variant']} {x['tokens']:,} seed={x['seed']} {x['dtype']} {x['cpu_threads']} threads fold{x['fold']} "
              f"| CPU {x['cpu_tps']:.2f} | GPU {x['gpu_tps']:.2f} | {x['cpu_over_gpu']:.3f}x | exact decode={x['exact_decode']}")
    if a.output:
        Path(a.output).write_text(json.dumps({"completed_evaluations":len(docs),"pairs":comparisons,
                                             "aggregation":aggregate,"cpu_gpu":cross},indent=2))


if __name__=="__main__":
    main()
