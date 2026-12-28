"""Quality-first, GPU-only evaluation protocol. No model or dataset imports."""
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import random

VERSION="0.13.1"
HARNESS_VERSION="0.4.11"
CORE=("MMLU-Pro","MMLU-Redux","C-Eval","SuperGPQA","IFEval","MMMLU")
CATALOG={
    "MMLU-Pro":("leaderboard_mmlu_pro",),
    "MMLU-Redux":("mmlu_redux","mmlu_redux_multiple_choice","mmlu_redux_mc"),
    "C-Eval":("ceval-valid","ceval"),
    "SuperGPQA":(),
    "IFEval":("ifeval",),
    "MMMLU":(),
    "GPQA":("gpqa_diamond_generative_n_shot","gpqa_diamond","gpqa_diamond_zeroshot"),
    "MMLU-ProX":("mmlu_prox",),
    "Global PIQA":("global_piqa",),
}
# These are NOT scored with a substituted dataset or a fabricated score.
NOT_VETTED=("IFBench","MultiChallenge","AA-LCR","LongBench v2","HMMT Feb 25",
    "HMMT Nov 25","BFCL-V4","TAU2-Bench","NOVA-63","INCLUDE","PolyMATH",
    "WMT24++","MAXIFE")
# Qwen-published figures supplied by the user, different evaluation protocols.
QWEN_PUBLISHED={
    "MMLU-Pro":[69.6,40.2,55.3,29.7],
    "MMLU-Redux":[84.2,64.4,69.2,48.5],
    "C-Eval":[80.2,61.0,65.2,46.4],
    "SuperGPQA":[42.8,21.0,30.4,16.9],
    "IFEval":[83.4,68.2,61.2,52.1],
    "MMMLU":[64.9,46.7,56.9,34.1],
}
QWEN_MODELS=("Qwen/Qwen3-4B-Instruct-2507","Qwen/Qwen3-1.7B",
             "Qwen/Qwen3.5-2B","Qwen/Qwen3.5-0.8B")


def digest(value):
    return hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True,
        separators=(",",":"),default=str,allow_nan=False).encode()).hexdigest()


def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False,default=str))
    tmp.replace(path)


def balanced_samples(sizes,limit,seed,excluded=None):
    """Fixed total across leaf tasks, never limit per leaf. Sample without replacement."""
    if limit<1 or any(n<0 for n in sizes.values()):raise ValueError("invalid sample sizes")
    rng=random.Random(seed)
    excluded=excluded or {}
    excluded={k:set(v) for k,v in excluded.items()}
    available={k:[i for i in range(n) if i not in excluded.get(k,())] for k,n in sizes.items()}
    sizes={k:len(v) for k,v in available.items()}
    names=sorted(k for k,n in sizes.items() if n)
    counts=defaultdict(int)
    target=min(limit,sum(sizes.values()))
    while sum(counts.values())<target:
        pool=[k for k in names if counts[k]<sizes[k]]
        rng.shuffle(pool)
        for k in pool:
            if sum(counts.values())==target:break
            counts[k]+=1
    return {k:sorted(rng.sample(available[k],counts[k])) for k in sorted(counts) if counts[k]>0}


def active_leaves(row):
    """Empty legacy leaves mean no selected questions, never the entire task.

    Keep the original manifest/selection IDs for existing experiment reports.
    Validation occurs before filtering, so the manifest is not silently edited.
    """
    leaves=row["leaves"]
    if row.get("selection_id")!=digest(leaves):raise ValueError("benchmark selection digest mismatch")
    chosen={}
    for name,info in leaves.items():
        idx=info["indices"]
        if not isinstance(idx,list) or any(type(i) is not int or i<0 for i in idx) or len(set(idx))!=len(idx):
            raise ValueError(f"{name}: invalid sample indices")
        if idx:chosen[name]=info
    if not chosen or sum(len(i["indices"]) for i in chosen.values())!=row["samples"]:
        raise ValueError("selected sample count mismatch")
    return chosen


def retained_quality_rows(previous,report,manifest):
    """Resume only identical model/revision, protocol, hardware and manifests."""
    for key in ("model","native","checkpoint_id","revision","engine","manifest_id",
                "excluded_manifest_id","harness","protocol","gpu"):
        if previous.get(key)!=report.get(key):raise ValueError(f"resume {key} mismatch")
    if not report.get("native") and not report.get("revision"):
        # A floating HF revision cannot establish identical weights.
        return {}
    retained={}
    for name,row in manifest["benchmarks"].items():
        old=previous.get("benchmarks",{}).get(name,{})
        if row.get("status")!="ready" or old.get("status")!="completed":continue
        if old.get("sample_id")!=row["selection_id"] or old.get("samples")!=row["samples"] or not old.get("metrics"):
            continue
        selected=active_leaves(row);leafs=old.get("leaf_metrics",{})
        if set(leafs)!=set(selected):continue
        # Same per-example document IDs and counts, not merely aggregate score.
        valid=True
        for task,info in selected.items():
            leaf=leafs[task];idx=info["indices"];per=leaf.get("per_example",{})
            if leaf.get("samples")!=len(idx) or len(per)!=len(idx) or {k.split(":",1)[0] for k in per}!=set(map(str,idx)):
                valid=False;break
        if valid:retained[name]=old
    return retained


def checkpoint_fingerprint(folder):
    """Content ID, not a local filesystem path."""
    root=Path(folder);h=hashlib.sha256()
    for name in ("metadata.json","weights.pt"):
        with (root/name).open("rb") as f:
            for chunk in iter(lambda:f.read(8*1024*1024),b""):h.update(chunk)
    return h.hexdigest()


def weighted_metrics(rows):
    totals=defaultdict(float);weights=defaultdict(int)
    for count,metrics in rows:
        for name,value in metrics.items():
            if isinstance(value,(int,float)) and math.isfinite(value) and not name.startswith("alias") and "stderr" not in name:
                totals[name]+=count*value;weights[name]+=count
    return {name:totals[name]/weights[name] for name in sorted(totals)}


def quality_gate(reference,candidate,tolerance=0.0):
    """Require the identical model and examples and no measured quality regression."""
    reasons=[]
    for k in ("checkpoint_id","manifest_id","protocol"):
        if reference.get(k)!=candidate.get(k):reasons.append(f"{k} mismatch")
    if reference.get("status")!="completed" or candidate.get("status")!="completed":
        reasons.append("incomplete quality evaluation")
    rb=reference.get("benchmarks",{});cb=candidate.get("benchmarks",{})
    if set(rb)!=set(cb) or not rb:reasons.append("benchmark coverage mismatch")
    checked=0
    for name,base in rb.items():
        new=cb.get(name,{})
        if base.get("status")!="completed" or new.get("status")!="completed":
            reasons.append(f"{name}: not completed");continue
        if base.get("samples")!=new.get("samples") or base.get("sample_id")!=new.get("sample_id"):
            reasons.append(f"{name}: sample mismatch");continue
        a,b=base.get("metrics",{}),new.get("metrics",{})
        if not a or set(a)!=set(b):
            reasons.append(f"{name}: metric mismatch");continue
        if base.get("truncated_requests") or new.get("truncated_requests"):
            reasons.append(f"{name}: truncated contexts");continue
        for metric,value in a.items():
            # Initial suite only correctness metrics (higher is better).
            if not isinstance(value,(int,float)) or not isinstance(b[metric],(int,float)) or not math.isfinite(value) or not math.isfinite(b[metric]):
                reasons.append(f"{name}:{metric} nonfinite");continue
            checked+=1
            if b[metric]+tolerance<value:reasons.append(f"{name}:{metric} regressed")
        # Do not let an improvement on one question hide another regression.
        for leaf,old in base.get("leaf_metrics",{}).items():
            now=new.get("leaf_metrics",{}).get(leaf,{})
            x,y=old.get("per_example",{}),now.get("per_example",{})
            if not x or set(x)!=set(y):
                reasons.append(f"{name}/{leaf}: per-example coverage mismatch");continue
            for key,metrics in x.items():
                for metric,value in metrics.items():
                    other=y[key].get(metric)
                    if isinstance(value,(bool,int,float)) and isinstance(other,(bool,int,float)):
                        if other+tolerance<value:reasons.append(f"{name}/{leaf}/{key}:{metric} regressed")
                    elif isinstance(value,list) and isinstance(other,list) and len(value)==len(other):
                        if any(isinstance(v,(bool,int,float)) and isinstance(w,(bool,int,float)) and w+tolerance<v for v,w in zip(value,other)):
                            reasons.append(f"{name}/{leaf}/{key}:{metric} regressed")
                    elif other!=value:reasons.append(f"{name}/{leaf}/{key}:{metric} changed")
    if not checked:reasons.append("no paired metrics")
    return {"passed":not reasons,"checked_metrics":checked,"reasons":reasons,
            "tolerance":tolerance,"scope":"finite sample non-regression screen, not proof of equivalence"}
