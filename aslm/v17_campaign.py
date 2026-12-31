"""V17: train a genuinely smaller native student, then evaluate on one GPU.

Teacher and student are never resident on CUDA simultaneously. Cached sparse
probabilities include the complementary tail, and intermediate targets are
dimension-independent token relations. No teacher layers are copied.
"""
import argparse
from dataclasses import asdict
import gc
import hashlib
import json
import math
from pathlib import Path
import random
import time
from types import SimpleNamespace

import torch
from .v17_config import (TEACHER, REVISION, TEACHER_PARAMETERS, TRANSFORMERS,
                         BUDGET, StudentSpec, make_spec, student_counts)
from .v17_model import StudentLM, relations, tap_indices
from .v17_kd import teacher_groups, losses
from .v13_protocol import CORE, write_json
from .v14_campaign import corpus, heldout, cache_audit, speed, quality, compare_quality
from .v14_ops import backbone
from .v13_tasks import make_manifest, validate_manifest
from .v16_colab import text_samples, window_key
from .v16_campaign import atomic_save


def read(path):
    return json.loads(Path(path).read_text())


def clean():
    gc.collect()
    torch.cuda.empty_cache()


def teacher(a):
    import transformers
    from transformers import AutoTokenizer, AutoModelForCausalLM
    if transformers.__version__ != TRANSFORMERS:
        raise RuntimeError(f"Expected Transformers {TRANSFORMERS}, got {transformers.__version__}")
    tok = AutoTokenizer.from_pretrained(TEACHER, revision=REVISION, trust_remote_code=False)
    m = AutoModelForCausalLM.from_pretrained(TEACHER, revision=REVISION, dtype=getattr(torch,a.dtype),
                                             trust_remote_code=False).eval().requires_grad_(False)
    if sum(p.numel() for p in m.parameters()) != TEACHER_PARAMETERS or len(backbone(m).layers) != 24:
        raise RuntimeError("Teacher parameter or layer count differs from pinned architecture")
    if getattr(m.config, "_commit_hash", None) not in (None, REVISION):
        raise RuntimeError("Teacher revision mismatch")
    return m.to(a.device), tok


@torch.no_grad()
def embedding_init(m, rank, seed):
    """Sampled PCA in teacher embedding space; only native low-rank coordinates saved."""
    w = m.get_input_embeddings().weight
    if rank > min(w.shape): raise ValueError("embedding rank too large")
    rng = torch.Generator(device="cpu").manual_seed(seed)
    ids = torch.randperm(w.shape[0], generator=rng)[:min(4096, w.shape[0])].to(w.device)
    sample = w.index_select(0, ids).float()
    # Deterministic seed; randomized PCA, no full vocabulary SVD.
    torch.manual_seed(seed)
    _, _, directions = torch.pca_lowrank(sample, q=rank, center=False, niter=2)
    pieces = [w[start:start+4096].float().matmul(directions).cpu()
              for start in range(0, w.shape[0], 4096)]
    coords = torch.cat(pieces)
    return coords * (.02 / coords.square().mean().sqrt().clamp_min(1e-8))


def architecture_spec(a, vocab):
    if a.architecture=="v18":
        from .v18_config import make_spec as make_spectral_spec
        return make_spectral_spec(vocab,global_rank=a.global_rank,rope=not a.no_rope,
                                  learned_support=not a.fixed_support)
    return make_spec(vocab)


def architecture_counts(c):
    if hasattr(c,"global_rank"):
        from .v18_config import spectral_counts
        return spectral_counts(c)
    return student_counts(c)


def architecture_model(config):
    if "global_rank" in config:
        from .v18_config import GlobalSpectralSpec
        from .v18_model import GlobalSpectralLM
        c=GlobalSpectralSpec(**config)
        return c,GlobalSpectralLM(c)
    c=StudentSpec(**config)
    return c,StudentLM(c)


def target_root(a):
    return a.teacher_cache if a.teacher_cache is not None else a.output


def manifest(a, m, c):
    return {"teacher": TEACHER, "revision": REVISION, "teacher_parameters": TEACHER_PARAMETERS,
            "transformers": TRANSFORMERS, "dtype": a.dtype, "device": torch.cuda.get_device_name(0),
            "config": asdict(c), "counts": architecture_counts(c), "architecture":a.architecture, "context": a.context,
            "keep": a.keep, "topk": a.topk, "temperature": a.temperature, "seed": a.seed,
            "train_windows": a.train_windows, "validation_windows": a.validation_windows,
            "test_windows": a.test_windows, "embedding_init": "sampled_teacher_PCA",
            "corpus": "Salesforce/wikitext/wikitext-103-raw-v1",
            "teacher_vocab": int(m.get_output_embeddings().weight.shape[0])}


@torch.no_grad()
def prepare(a):
    out = a.output
    if a.teacher_cache is not None:
        meta,_=load_data(a)
        write_json(out/"shared-targets.json",meta)
        print("Validated shared teacher targets:",target_root(a),flush=True)
        return
    if (out/"targets.json").exists():
        raise FileExistsError("Target cache already committed; use --phase train or a fresh output directory")
    m, tok = teacher(a)
    vocab = int(m.get_output_embeddings().weight.shape[0])
    c = architecture_spec(a,vocab)
    meta = manifest(a,m,c)
    if m.get_input_embeddings().weight.shape[0] != vocab or len(tok) > vocab:
        raise ValueError("teacher tokenizer/input/output vocabulary mismatch")
    if a.topk >= vocab: raise ValueError("topk must be below vocabulary")
    print(f"Native student budget: {meta['counts']['trainable_parameters']:,} / {BUDGET:,}", flush=True)
    windows = {s:corpus(tok,s,n,a.context,a.seed+i) for i,(s,n) in enumerate(
        (("train",a.train_windows),("validation",a.validation_windows),("test",a.test_windows)))}
    hashes = {s:[window_key(w) for w in rows] for s,rows in windows.items()}
    for x,y in (("train","validation"),("train","test"),("validation","test")):
        if set(hashes[x]) & set(hashes[y]): raise ValueError("corpus window leakage")
    atomic_save(windows,out/"windows.pt")
    atomic_save(embedding_init(m,c.embedding_rank,a.seed),out/"embedding-init.pt")
    print("Teacher vocabulary PCA initialization complete",flush=True)
    path=out/"targets";path.mkdir(exist_ok=True)
    taps=tap_indices(24); captured={}
    def hook(i):
        def capture(_, __, value):
            h=value[0] if isinstance(value,tuple) else value
            captured[i]=relations(h[:,-a.keep:]).cpu()
        return capture
    handles=[backbone(m).layers[i].register_forward_hook(hook(i)) for i in taps]
    started=time.monotonic()
    try:
        for i,w in enumerate(windows["train"],1):
            captured.clear()
            z=m(input_ids=w[:,:-1].to(a.device),use_cache=False,logits_to_keep=a.keep).logits
            if z.shape != (1,a.keep,vocab): raise ValueError("unexpected teacher logits shape")
            ids,logp=teacher_groups(z,a.topk,a.temperature)
            rel=torch.stack([captured[j] for j in taps],dim=1)
            if not torch.isfinite(logp).all() or not torch.isfinite(rel).all():
                raise FloatingPointError("nonfinite teacher targets")
            atomic_save({"window":hashes["train"][i-1],"ids":ids.cpu(),"logp":logp.cpu(),"relations":rel},
                        path/f"{i-1:07d}.pt")
            if i%10==0 or i==len(windows["train"]):
                print(f"Teacher {i}/{len(windows['train'])} | ETA {(len(windows['train'])-i)*(time.monotonic()-started)/i:.0f}s",flush=True)
    finally:
        for h in handles:h.remove()
    meta["windows"]=hashes
    write_json(out/"targets.json",meta)
    del m,tok,windows;clean()


def load_data(a):
    root=target_root(a)
    meta=read(root/"targets.json")
    for key in ("context","keep","topk","temperature","seed","dtype","train_windows",
                "validation_windows","test_windows"):
        if meta[key]!=getattr(a,key):raise ValueError(f"Target cache mismatch: {key}")
    if meta["revision"]!=REVISION or meta["teacher"]!=TEACHER or meta["teacher_parameters"]!=TEACHER_PARAMETERS:
        raise ValueError("wrong teacher cache")
    c=architecture_spec(a,meta["teacher_vocab"])
    if meta["config"]["embedding_rank"]!=c.embedding_rank or meta["config"]["vocab_size"]!=c.vocab_size:
        raise ValueError("embedding cache incompatible with student")
    if a.teacher_cache is None and meta["config"]!=asdict(c):
        raise ValueError("architecture changed; use a new output directory and --teacher-cache")
    meta={**meta,"config":asdict(c),"counts":architecture_counts(c),"architecture":a.architecture}
    windows=torch.load(root/"windows.pt",weights_only=True,map_location="cpu")
    for name,rows in windows.items():
        if [window_key(w) for w in rows]!=meta["windows"][name]:raise ValueError("corpus cache mismatch")
    return meta, windows


# Three progressive objectives. Every native layer is trainable throughout.
# Stage one emphasizes hard labels/geometry, stage two teacher distributions,
# stage three low-rate consolidation. Weights sum to one.
STAGES = (
    ("representation", .20, (0.50,0.25,0.25), 3e-4,2e-4),
    ("distribution",   .60, (0.20,0.70,0.10), 2e-4,8e-5),
    ("consolidation",  .20, (0.45,0.50,0.05), 8e-5,5e-5),
)


def train(a):
    meta, windows=load_data(a);out=a.output
    if a.teacher_cache is not None:write_json(out/"shared-targets.json",meta)
    if (out/"student.pt").exists():raise FileExistsError("Student exists; use a fresh run or evaluate the checkpoint")
    torch.manual_seed(a.seed);random.seed(a.seed)
    c,m=architecture_model(meta["config"])
    n=sum(p.numel() for p in m.parameters())
    if n!=architecture_counts(c)["trainable_parameters"] or n>BUDGET:raise AssertionError("parameter budget mismatch")
    m.embed.weight.data.copy_(torch.load(target_root(a)/"embedding-init.pt",weights_only=True,map_location="cpu"))
    m=m.to(a.device)
    m.activation_checkpointing=a.checkpoint_activations
    opt=torch.optim.AdamW(m.parameters(),lr=STAGES[0][3],weight_decay=.01,foreach=False)
    # Training always uses FP32 master parameters and optimizer states.
    bf16=a.dtype=="bfloat16"
    def validation():
        # Evaluate at the declared deployment dtype; autocast only when training
        # and validation use identical FP32 master weights (no destructive casts).
        with torch.autocast(device_type="cuda",dtype=torch.bfloat16,enabled=bf16):
            result=heldout(m,windows["validation"],a.device,a.keep)
        m.train()
        return result
    initial=validation()
    report={"status":"running","architecture":a.architecture,"config":asdict(c),"parameters":n,"parameter_reduction":1-n/TEACHER_PARAMETERS,
            "planned_steps":a.steps,"unique_training_windows":len(windows["train"]),
            "input_tokens_in_distinct_windows":len(windows["train"])*a.context,
            "input_token_exposures":0,"supervised_tokens":0,"steps":0,"stages":[],
            "initial_validation":initial,"best_validation":None,"best_stage":None,
            "training_precision":"FP32 master + BF16 autocast" if bf16 else "FP32",
            "max_train_minutes":a.max_train_minutes,"seed":a.seed}
    write_json(out/"training.json",report)
    budget=a.max_train_minutes*60
    total_start=time.monotonic()
    best=math.inf;order=list(range(len(windows["train"])));rng=random.Random(a.seed);rng.shuffle(order)
    for stage_index,(name,fraction,weights,lr0,lr1) in enumerate(STAGES):
        # Per-stage budgets guarantee a time-limited run still visits all stages.
        planned=(max(1,int(a.steps*STAGES[0][1])) if stage_index==0 else
                 max(1,int(a.steps*STAGES[1][1])) if stage_index==1 else
                 max(1,a.steps-sum(max(1,int(a.steps*s[1])) for s in STAGES[:2])))
        start=time.monotonic();done=0
        if hasattr(m,"set_training_stage"):m.set_training_stage(stage_index)
        m.train()
        for step in range(planned):
            if step and budget>0 and time.monotonic()-start>=budget*fraction:break
            j=report["steps"]%len(order)
            if j==0 and report["steps"]:rng.shuffle(order)
            index=order[j]
            w=windows["train"][index]
            row=torch.load(target_root(a)/"targets"/f"{index:07d}.pt",weights_only=True,map_location="cpu")
            if row["window"]!=meta["windows"]["train"][index]:raise ValueError("target cache row does not match tokens")
            w=w.to(a.device);row={k:v.to(a.device) for k,v in row.items() if k!="window"}
            progress=step/max(1,planned-1)
            if budget>0:progress=max(progress,min(1,(time.monotonic()-start)/(budget*fraction)))
            lr=lr0*(lr1/lr0)**progress
            for g in opt.param_groups:g["lr"]=lr
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda",dtype=torch.bfloat16,enabled=bf16):
                result,features=m(w[:,:-1],logits_to_keep=a.keep,return_relations=True)
            loss,components=losses(result.logits,w[:,1:][:,-a.keep:],features,row["ids"],row["logp"],
                                   row["relations"],a.temperature,weights)
            if not torch.isfinite(loss):raise FloatingPointError("nonfinite distillation loss")
            loss.backward()
            grad=torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
            opt.step();done+=1
            report["steps"]+=1;report["input_token_exposures"]+=a.context;report["supervised_tokens"]+=a.keep
            if done==1 or done%a.log_every==0 or done==planned:
                elapsed=time.monotonic()-start
                remaining=(planned-done)*elapsed/done
                if budget>0:remaining=min(remaining,max(0,budget*fraction-elapsed))
                last={"stage":name,"step":done,"planned":planned,"lr":lr,"loss":float(loss.detach()),
                      "CE":float(components[0].detach()),"KL":float(components[1].detach()),
                      "relation":float(components[2].detach()),"grad_norm":float(grad)}
                report["last"]=last
                print(f"{name} {done}/{planned} | total {report['steps']}/{a.steps} | "
                      f"loss={last['loss']:.4f} CE={last['CE']:.4f} KL={last['KL']:.4f} "
                      f"lr={lr:.2e} | stage ETA {remaining:.0f}s",flush=True)
                write_json(out/"training.json",report)
            del result,features,loss,components,row
        opt.zero_grad(set_to_none=True)
        val=validation()
        entry={"name":name,"steps":done,"planned_steps":planned,"weights":weights,
               "seconds":time.monotonic()-start,"validation":val}
        if hasattr(m,"routing_report"):
            entry["routing_mode"]="soft-full-bank" if stage_index==0 else "hard-active-bank"
            entry["routing"]=m.routing_report()
        report["stages"].append(entry)
        if val["nll"]<best:
            best=val["nll"];report["best_validation"]=val;report["best_stage"]=name
            report["selected_step"]=report["steps"];report["selected_input_token_exposures"]=report["input_token_exposures"]
            # One selected FP32 checkpoint; no multi-GB optimizer checkpoints.
            atomic_save({"config":asdict(c),"architecture":a.architecture,"state":m.state_dict(),"teacher":TEACHER,
                         "revision":REVISION,"selected_step":report["steps"],"selected_stage":name,
                         "validation":val},out/"student.pt")
            print(f"Selected checkpoint: {name} | validation PPL {val['perplexity']:.3f}",flush=True)
        write_json(out/"training.json",report)
    report["status"]="completed" if report["steps"]>=a.steps else "time_limited"
    report["elapsed_seconds"]=time.monotonic()-total_start
    write_json(out/"training.json",report)
    del m,opt;clean()


def file_sha256(path):
    h=hashlib.sha256()
    with open(path,"rb") as fp:
        for chunk in iter(lambda:fp.read(8*1024*1024),b""):h.update(chunk)
    return h.hexdigest()


def evaluate_models(a):
    meta,windows=load_data(a);out=a.output
    if a.teacher_cache is not None:write_json(out/"shared-targets.json",meta)
    ckpt=out/"student.pt"
    if not ckpt.exists():raise FileNotFoundError("Student checkpoint unavailable")
    setup=SimpleNamespace(device=a.device,dtype=a.dtype,prompts=a.prompts,tokens=a.tokens,
                          repeats=a.repeats,max_context=a.max_context,max_gen=a.max_gen,output=out)
    manifest_path=out/"fast50-manifest.json"
    if a.fast50:
        if not manifest_path.exists():make_manifest(list(CORE),50,a.seed+31,str(manifest_path))
        validate_manifest(read(manifest_path))
    report={"status":"running","architecture":a.architecture,"config":meta["config"],
            "identity":{"teacher_revision":REVISION,"dtype":a.dtype,"gpu":torch.cuda.get_device_name(0),
                        "test_windows":meta["windows"]["test"],"keep":a.keep,"context":a.context,
                        "seed":a.seed,"decode_prompts":a.prompts,"decode_tokens":a.tokens,"decode_repeats":a.repeats,
                        "max_context":a.max_context,"max_gen":a.max_gen},
            "parameter_reduction":1-meta["counts"]["trainable_parameters"]/TEACHER_PARAMETERS,
            "counts":meta["counts"],"quality_protocol":"matched raw-prompt zero-shot; not published Qwen scores",
            "speed_protocol":"single-resident GPU, batch 1, same context, fixed greedy generation",
            "models":{}}
    def eval_one(model,tok,role,identity):
        model.eval()
        audit=cache_audit(model,windows["test"],a.device,getattr(torch,a.dtype))
        metrics={"lm":heldout(model,windows["test"],a.device,a.keep),"cache_audit":audit,
                 "parameters":sum(p.numel() for p in model.parameters()),
                 "parameter_bytes":sum(p.numel()*p.element_size() for p in model.parameters())}
        if audit["passed"]:
            metrics["gpu"]=speed(model,windows["test"],setup)
            metrics["gpu"]["memory_note"]="single resident model, absolute peak includes model and runtime"
            metrics["text"]=text_samples(model,tok,{"text_tokens":a.text_tokens},setup)
        else:metrics["gpu_error"]="cache audit failed; speed and text generation not qualified"
        if role=="student":
            with torch.no_grad():
                x=windows["test"][0][:,:-1].to(a.device)
                state=model(x,use_cache=True,logits_to_keep=1).past_key_values
                if hasattr(model,"routing_report"):metrics["routing"]=model.routing_report(state)
                else:
                    global_bytes=sum(sum(t.numel()*t.element_size() for t in cache)
                                     for b,cache in zip(model.blocks,state.states) if b.global_attention)
                    metrics["routing"]={"actual_global_kv_bytes":global_bytes,"cache_tokens":state.position,
                                        "total_cache_bytes":model.cache_bytes(state),
                                        "actual_delta_state_bytes":model.cache_bytes(state)-global_bytes,
                                        "additional_packed_weight_bytes":0}
                del state
        report["models"][role]=metrics
        write_json(out/"results.json",report)
        if a.fast50 and audit["passed"]:
            try:quality(model,tok,identity,manifest_path,setup,f"{role}-fast50.json")
            except Exception as exc:metrics["fast50_error"]=repr(exc)
            write_json(out/"results.json",report)
    t,tok=teacher(a)
    eval_one(t,tok,"teacher",{"model":TEACHER,"revision":REVISION,"native":False,
                               "parameters":TEACHER_PARAMETERS})
    del t;clean()
    payload=torch.load(ckpt,map_location="cpu",weights_only=True)
    if payload["config"]!=meta["config"] or payload["revision"]!=REVISION:raise ValueError("checkpoint identity mismatch")
    c,s=architecture_model(payload["config"]);s.load_state_dict(payload["state"],strict=True)
    del payload
    s=s.to(device=a.device,dtype=getattr(torch,a.dtype));s.eval()
    eval_one(s,tok,"student",{"model":"ASLM-376M-"+a.architecture,"revision":REVISION,"native":True,
                              "checkpoint_id":file_sha256(ckpt),
                              "parameters":meta["counts"]["trainable_parameters"]})
    r=report["models"]["teacher"];d=report["models"]["student"]
    report["perplexity_ratio"]=d["lm"]["perplexity"]/r["lm"]["perplexity"]
    report["gpu_speedup"]=(d["gpu"]["tokens_per_second"]/r["gpu"]["tokens_per_second"]
                           if "gpu" in r and "gpu" in d else None)
    if a.fast50 and all((out/f"{role}-fast50.json").exists() for role in ("teacher","student")):
        try:report["fast50"]=compare_quality(read(out/"teacher-fast50.json"),read(out/"student-fast50.json"),.04)
        except Exception as exc:report["fast50_error"]=repr(exc)
    report["quality_preserving_speed_claim_eligible"]=bool(
        report.get("fast50",{}).get("passed") and report["perplexity_ratio"]<=1.05
        and report["gpu_speedup"] is not None and report["gpu_speedup"]>1
        and r["cache_audit"]["passed"] and d["cache_audit"]["passed"]
        and r["gpu"]["repeat_stable"] and d["gpu"]["repeat_stable"])
    report["status"]="completed" if all(x["cache_audit"]["passed"] for x in (r,d)) and (
        not a.fast50 or "fast50" in report) else "partial"
    write_json(out/"results.json",report)
    print(json.dumps({k:v for k,v in report.items() if k!="models"},indent=2),flush=True)


def main(default_architecture="v17"):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--teacher-cache",type=Path,help="reuse read-only targets from a completed prepare phase")
    if default_architecture=="v18":
        p.add_argument("--global-rank",type=int,choices=(16,24,32,40,48,56,64),default=48)
        p.add_argument("--no-rope",action="store_true")
        p.add_argument("--fixed-support",action="store_true")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--phase",choices=("all","prepare","train","evaluate"),default="all")
    p.add_argument("--dtype",choices=("auto","float32","bfloat16"),default="auto")
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--context",type=int,default=128)
    p.add_argument("--keep",type=int,default=32)
    p.add_argument("--topk",type=int,default=128)
    p.add_argument("--temperature",type=float,default=2.)
    p.add_argument("--train-windows",type=int,default=1024)
    p.add_argument("--validation-windows",type=int,default=16)
    p.add_argument("--test-windows",type=int,default=50)
    p.add_argument("--steps",type=int,default=7813)
    p.add_argument("--max-train-minutes",type=float,default=90.)
    p.add_argument("--checkpoint-activations",action=argparse.BooleanOptionalAction,default=True)
    p.add_argument("--log-every",type=int,default=10)
    p.add_argument("--fast50",action=argparse.BooleanOptionalAction,default=True)
    p.add_argument("--max-context",type=int,default=2048)
    p.add_argument("--max-gen",type=int,default=256)
    p.add_argument("--prompts",type=int,default=5)
    p.add_argument("--tokens",type=int,default=64)
    p.add_argument("--repeats",type=int,default=2)
    p.add_argument("--text-tokens",type=int,default=64)
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    a.architecture=default_architecture
    if a.teacher_cache is not None and a.teacher_cache.resolve()==a.output.resolve():
        p.error("--teacher-cache must be a different completed prepare directory")
    if not torch.cuda.is_available():raise RuntimeError("A CUDA GPU is required")
    a.device="cuda:0";torch.cuda.set_device(0)
    if a.dtype=="auto":a.dtype="bfloat16" if (torch.cuda.get_device_capability(0)[0]>=8 and torch.cuda.is_bf16_supported()) else "float32"
    if a.dtype=="bfloat16" and not (torch.cuda.get_device_capability(0)[0]>=8 and torch.cuda.is_bf16_supported()):raise ValueError("Use float32 on non-BF16 GPUs")
    if a.smoke:
        a.context=32;a.keep=8;a.topk=16;a.train_windows=2;a.validation_windows=2;a.test_windows=2
        a.steps=3;a.max_train_minutes=0;a.fast50=False;a.prompts=1;a.tokens=8;a.repeats=1;a.text_tokens=8;a.log_every=1
    if not 1<=a.keep<=a.context or a.context<12 or a.steps<3 or min(
        a.train_windows,a.validation_windows,a.test_windows,a.topk,a.log_every,a.prompts,a.tokens,
        a.repeats,a.text_tokens)<1 or a.temperature<=0 or a.max_train_minutes<0:
        p.error("invalid training geometry/budget")
    a.output.mkdir(parents=True,exist_ok=True)
    print(f"GPU: {torch.cuda.get_device_name(0)} | dtype={a.dtype} | phase={a.phase}",flush=True)
    if a.phase in ("all","prepare"):prepare(a)
    if a.phase in ("all","train"):train(a)
    if a.phase in ("all","evaluate"):evaluate_models(a)


if __name__=="__main__":main()
