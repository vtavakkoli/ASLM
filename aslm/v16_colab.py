"""V16 single-resident-model GPU campaign for Colab/T4.

FP32 on T4 and BF16 on native-BF16 GPUs.  Lossless disk-cached teacher
targets let the global KD panel use the original objective without loading
two 2B models on CUDA.  No quantization or CPU execution during timing.
"""
import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import torch

from .v13_protocol import CORE, write_json
from .v13_tasks import make_manifest, validate_manifest
from .v14_campaign import freeze, heldout, logits, quality, compare_quality, relative_gate, speed
from .v14_ops import backbone
from .v15_campaign import (cleanup, converted, final_hidden, load_patch, save_patch,
                           safe_audit, set_precision, sync)
from .v15_ops import count_params
from .v16_campaign import atomic_save, settings

TEXT_PROMPTS = (
    "Artificial intelligence is",
    "Explain why the sky appears blue in two sentences.\nAnswer:",
    "What is 17 multiplied by 23?\nAnswer:",
    "Write a Python function that returns the largest number in a list.\nAnswer:",
    "The capital of Austria is",
)


def window_key(window):
    """Fingerprint complete token window, including supervised next token."""
    return hashlib.sha256(window.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def target_identity(cfg):
    meta=cfg["meta"]
    return {**{k:meta[k] for k in ("model","revision","transformers","parameters","dtype","gpu")},
            "context":cfg["context"],"keep":cfg["keep"]}


class CachedTargets:
    """Load at most one lossless target pair from disk per optimizer step."""
    def __init__(self, path, cfg, device):
        self.path=Path(path)
        self.device=device
        self.meta=json.loads((self.path/"manifest.json").read_text())
        if self.meta["identity"]!=target_identity(cfg):
            raise ValueError("teacher target manifest mismatch")
        self.keys=set(self.meta["windows"])
        self.keep=cfg["keep"]

    def __call__(self, window):
        key=window_key(window)
        if key not in self.keys:
            raise ValueError("uncached teacher window")
        row=torch.load(self.path/(key+".pt"),map_location="cpu",weights_only=True)
        if row["window"]!=key:
            raise ValueError("teacher target window mismatch")
        t,h=row["logits"],row["hidden"]
        if t.ndim!=3 or h.ndim!=3 or t.shape[:2]!=h.shape[:2] or t.shape[1]!=self.keep:
            raise ValueError("teacher target shape mismatch")
        return t.to(self.device),h.to(self.device)


def read(path):
    return json.loads(Path(path).read_text())


def load_one(cfg):
    """Load and verify exactly one model before entering each phase."""
    import transformers
    from transformers import AutoModelForCausalLM,AutoTokenizer
    m=cfg["meta"]
    if transformers.__version__!=m["transformers"]:
        raise RuntimeError("pinned Transformers version mismatch")
    tok=AutoTokenizer.from_pretrained(m["model"],revision=m["revision"],trust_remote_code=False)
    model=AutoModelForCausalLM.from_pretrained(m["model"],revision=m["revision"],
                  dtype=getattr(torch,cfg["dtype"]),trust_remote_code=False)
    sha=getattr(model.config,"_commit_hash",None)
    if sha is not None and sha!=m["revision"]:
        raise RuntimeError("teacher revision mismatch")
    if len(backbone(model).layers)!=24 or count_params(model)!=m["parameters"]:
        raise RuntimeError("teacher architecture/parameter count mismatch")
    if str(next(model.parameters()).dtype)!=m["dtype"]:
        raise RuntimeError("teacher precision mismatch")
    model=freeze(model.to("cuda:0"))
    if torch.cuda.get_device_name(0)!=m["gpu"]:
        raise RuntimeError("GPU changed within experiment")
    return model,tok


@torch.no_grad()
def cache_targets(teacher,windows,cfg,path,a):
    path.mkdir(parents=True,exist_ok=True)
    keys=[]
    for i,w in enumerate(windows):
        key=window_key(w)
        t,h=final_hidden(teacher,w[:,:-1].to(a.device),a.keep)
        if not torch.isfinite(t).all() or not torch.isfinite(h).all():
            raise FloatingPointError("nonfinite teacher targets")
        # No quantization/casting: save the exact model outputs at their source dtype.
        atomic_save({"window":key,"logits":t.detach().cpu().contiguous(),
                     "hidden":h.detach().cpu().contiguous()},path/(key+".pt"))
        keys.append(key)
        del t,h
        print(f"Teacher targets {i+1}/{len(windows)}",flush=True)
    write_json(path/"manifest.json",{"identity":target_identity(cfg),"windows":keys,
                "storage":"lossless, original dtype; one window loaded per KD step"})


def kd_windows(data,cfg):
    n=cfg["kd_windows"]
    if not 1<=n<=len(data["train"]):raise ValueError("invalid KD cache count")
    return data["train"][:n]


def pilot_settings(cfg,out):
    a=settings(cfg,out)
    a.tokens=cfg.get("speed_tokens",64)
    a.prompts=cfg.get("speed_prompts",3)
    a.repeats=cfg.get("speed_repeats",3)
    return a


@torch.no_grad()
def text_samples(model,tok,cfg,a):
    rows=[]
    stop=tok.eos_token_id
    for prompt in TEXT_PROMPTS:
        ids=tok.encode(prompt,add_special_tokens=False)
        if not ids:raise ValueError("empty text prompt")
        x=torch.tensor([ids],device=a.device,dtype=torch.long)
        torch.cuda.synchronize();start=time.perf_counter()
        out=logits(model,x,1,use_cache=True)
        generated=[]
        for i in range(cfg.get("text_tokens",64)):
            if not torch.isfinite(out.logits).all():raise FloatingPointError("nonfinite text logits")
            t=out.logits[:,-1].argmax(dim=-1,keepdim=True)
            token=int(t.item())
            if token==stop:break
            generated.append(token)
            if i+1<cfg.get("text_tokens",64):
                out=logits(model,t,1,out.past_key_values,True)
        torch.cuda.synchronize()
        row={"prompt":prompt,"completion":tok.decode(generated,skip_special_tokens=True),
             "token_ids":generated,"generated_tokens":len(generated),"seconds":time.perf_counter()-start}
        rows.append(row)
        print(f"TEXT {prompt!r} => {row['completion']!r}",flush=True)
    return rows


def metrics(model,tok,data,cfg,out,role):
    """Identical timed protocol for teacher/student, both alone on CUDA."""
    a=pilot_settings(cfg,out)
    report={"role":role,"gpu":cfg["meta"]["gpu"],"dtype":cfg["dtype"],
            "parameters":count_params(model),"layers":len(converted(model)),
            "screen":heldout(model,data["validation"],a.device,a.keep),
            "lm":heldout(model,data["test"],a.device,a.keep),
            "cache":safe_audit(model,data["test"],a)}
    path=out/(role+"-metrics.json")
    write_json(path,report)
    if not report["cache"]["passed"]:
        raise RuntimeError(f"{role} cache audit failed; cached timing is not qualified")
    report["speed"]=speed(model,data["test"],a)
    report["speed"]["memory_note"]="single resident model on CUDA, same pinned dtype"
    write_json(path,report)
    report["texts"]=text_samples(model,tok,cfg,a)
    write_json(path,report)
    return report


def baseline(cfg,out):
    a=pilot_settings(cfg,out)
    data=torch.load(out/"windows.pt",weights_only=True)
    model,tok=load_one(cfg)
    cache_targets(model,kd_windows(data,cfg),cfg,out/"teacher-targets",a)
    metrics(model,tok,data,cfg,out,"teacher")


def check_entries(entries,k):
    if sorted((e["layer"],e["k"]) for e in entries)!=[(i,k) for i in range(24)]:
        raise RuntimeError("incomplete or inconsistent forced FFN replacement")


def recover(cfg,out,k,deadline):
    a=pilot_settings(cfg,out)
    a.lr_start,a.lr_end=2e-5,1e-6
    data=torch.load(out/"windows.pt",weights_only=True)
    folder=out/f"k{k}";a.output=folder
    patch=folder/"candidate-patch.pt"
    entries=[torch.load(folder/f"layer-{i:02d}.pt",map_location="cpu",weights_only=True) for i in range(24)]
    check_entries(entries,k)
    atomic_save({"format":"aslm-v15-patch-v1","teacher":cfg["meta"],"entries":entries},patch)
    del entries
    student,_=load_one(cfg)
    load_patch(student,patch,cfg["meta"]["revision"])
    if len(converted(student))!=24:raise RuntimeError("not all FFNs replaced")
    # Keep one consolidated checkpoint.  The original files are deleted only
    # after the consolidated checkpoint was loaded and validated.
    for i in range(24):(folder/f"layer-{i:02d}.pt").unlink()
    targets=CachedTargets(out/"teacher-targets",cfg,a.device)
    train=kd_windows(data,cfg)
    base=read(out/"teacher-metrics.json")["screen"]
    current=heldout(student,data["validation"],a.device,a.keep)
    initial=current
    audit=safe_audit(student,data["validation"],a)
    rows=[];exposures=0;started=time.monotonic()
    def report():
        write_json(folder/"rank.json",{"rank":k,"layers":len(converted(student)),
            "parameters":count_params(student),"baseline":base,"initial":initial,"screen":current,
            "ppl_ratio":current["perplexity"]/base["perplexity"],"cache_passed":audit["passed"],"cache":audit,
            "sync_token_exposures":exposures,"sync_panels":len(rows),
            "accepted_panels":sum(r["status"]=="passed" for r in rows),
            "seconds":time.monotonic()-started,"teacher_targets":"lossless disk cache"})
    report()
    if not audit["passed"]:raise RuntimeError("forced model cache audit failed")
    panel=0;panel_seconds=30.
    target=cfg["sync_tokens_per_rank"]
    while exposures<target and time.monotonic()+max(90,panel_seconds*1.5)<deadline:
        samples=train[:];random.Random(a.seed+panel+100*k).shuffle(samples)
        before=time.monotonic()
        current=sync(None,student,samples,data["validation"],current,current,a,rows,
                     only_indices={panel%24},teacher_targets=targets)
        exposures+=a.sync_steps*a.context;panel+=1
        panel_seconds=time.monotonic()-before
        write_json(folder/"sync-live.json",{"panels":panel,"sync_token_exposures":exposures,
            "screen":current,"accepted_panels":sum(r["status"]=="passed" for r in rows)})
        if panel%6==0 or exposures>=target:
            save_patch(student,cfg["meta"],patch);report()
        print(f"K{k} KD panel {panel}, {exposures:,}/{target:,} exposures; "
              f"PPL {current['perplexity']:.3f}; time budget left {max(0,deadline-time.monotonic()):.0f}s",flush=True)
    audit=safe_audit(student,data["validation"],a)
    save_patch(student,cfg["meta"],patch);report()
    if not audit["passed"]:raise RuntimeError("final cache audit failed")


def candidate_model(cfg,out,k):
    model,tok=load_one(cfg)
    load_patch(model,out/f"k{k}"/"candidate-patch.pt",cfg["meta"]["revision"])
    if [(i,m.k) for i,m in converted(model)]!=[(i,k) for i in range(24)]:
        raise RuntimeError("candidate is not the complete requested spectral model")
    return model,tok


def candidate(cfg,out,k):
    model,tok=candidate_model(cfg,out,k)
    data=torch.load(out/"windows.pt",weights_only=True)
    metrics(model,tok,data,cfg,out,"candidate")


def manifest(out):
    path=out/"fast50-manifest.json"
    make_manifest(list(CORE),50,1092,str(path))
    validate_manifest(read(path))


def fast50(cfg,out,k,role):
    a=pilot_settings(cfg,out)
    path=out/"fast50-manifest.json"
    validate_manifest(read(path))
    model,tok=load_one(cfg) if role=="teacher" else candidate_model(cfg,out,k)
    quality(model,tok,{**cfg["meta"],"parameters":count_params(model)},path,a,role+"-fast50.json")


def compare_reports(t,s):
    if (t["gpu"],t["dtype"])!=(s["gpu"],s["dtype"]):raise ValueError("unmatched hardware/precision")
    if t["layers"]!=0 or s["layers"]!=24:raise ValueError("incomplete replacement")
    ts,ss=t["speed"],s["speed"]
    if ts["generated_tokens"]!=ss["generated_tokens"]:raise ValueError("unmatched speed workload")
    texts=[]
    for x,y in zip(t["texts"],s["texts"]):
        if x["prompt"]!=y["prompt"]:raise ValueError("unmatched text prompts")
        prefix=0
        for a,b in zip(x["token_ids"],y["token_ids"]):
            if a!=b:break
            prefix+=1
        texts.append({"prompt":x["prompt"],"teacher":x["completion"],"candidate":y["completion"],
             "exact_tokens":x["token_ids"]==y["token_ids"],"common_prefix_tokens":prefix})
    if len(texts)!=len(TEXT_PROMPTS):raise ValueError("incomplete text comparisons")
    return {"teacher_parameters":t["parameters"],"candidate_parameters":s["parameters"],"compressed_layers":s["layers"],
        "teacher_lm":t["lm"],"candidate_lm":s["lm"],"ppl_passed":relative_gate(t["lm"],s["lm"],1.05),
        "teacher_speed":ts,"candidate_speed":ss,"speedup":ss["tokens_per_second"]/ts["tokens_per_second"],
        "cache_passed":t["cache"]["passed"] and s["cache"]["passed"],"repeat_stable":ts["repeat_stable"] and ss["repeat_stable"],
        "text_comparisons":texts,"teacher_gpu":t["gpu"],"dtype":t["dtype"]}


def summarize(out,k):
    summary={"rank":k,"status":"partial","quality_preserving_speed_claim":False,
             "two_x_achieved":False,"note":"Colab screening only; not independent Fast500 confirmation"}
    rank=out/f"k{k}"/"rank.json"
    if rank.is_file():summary["rank_result"]=read(rank)
    t,s=out/"teacher-metrics.json",out/"candidate-metrics.json"
    if t.is_file() and s.is_file():
        try:summary["independent"]=compare_reports(read(t),read(s))
        except (KeyError,ValueError) as e:summary["independent_error"]=str(e)
    t,s=out/"teacher-fast50.json",out/"candidate-fast50.json"
    if t.is_file() and s.is_file():
        try:
            ref,cand=read(t),read(s)
            for key in ("model","revision","engine","manifest_id","protocol","gpu"):
                if ref.get(key)!=cand.get(key):raise ValueError(f"unmatched Fast50 {key}")
            if ref["status"]!="completed" or cand["status"]!="completed":raise ValueError("partial Fast50")
            summary["fast50"]=compare_quality(ref,cand,.04)
        except (KeyError,ValueError,RuntimeError) as e:summary["fast50_error"]=str(e)
    if "independent" in summary and "fast50" in summary:
        summary["status"]="completed_screening"
    write_json(out/"summary.json",summary)
    print(json.dumps(summary,indent=2),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=["baseline","recover","candidate","manifest","fast50","summary"])
    p.add_argument("--config",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--rank",type=int,choices=[4,6,7],default=7)
    p.add_argument("--deadline",type=float,default=0.)
    p.add_argument("--role",choices=["teacher","candidate"])
    a=p.parse_args()
    cfg=read(a.config)
    torch.set_num_threads(2);torch.manual_seed(cfg["seed"])
    if a.phase=="manifest":manifest(a.output);return
    if a.phase=="summary":summarize(a.output,a.rank);return
    if not torch.cuda.is_available():raise RuntimeError("CUDA required")
    set_precision()
    if a.phase=="baseline":baseline(cfg,a.output)
    elif a.phase=="recover":recover(cfg,a.output,a.rank,a.deadline)
    elif a.phase=="candidate":candidate(cfg,a.output,a.rank)
    else:
        if not a.role:p.error("--role required for Fast50")
        fast50(cfg,a.output,a.rank,a.role)


if __name__=="__main__":
    main()
