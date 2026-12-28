"""GPU-only gated V0.14 conversion, distillation and independent Fast-50 evaluation."""
import argparse
import gc
import hashlib
import json
import math
from pathlib import Path
import random
import shutil
import time
from types import SimpleNamespace

import torch
from torch.nn import functional as F
from .v14_ops import SpectralMLP, NativeDeltaSpectral, IdentityRotary, backbone, replaced
from .v13_protocol import CORE, write_json
from .v13_quality import evaluate
from .v13_tasks import make_manifest, validate_manifest


def freeze(module):
    module.requires_grad_(False)
    module.eval()
    return module


def load_pair(model_id,revision,dtype,device):
    from transformers import AutoModelForCausalLM,AutoTokenizer,AutoConfig
    import transformers
    cfg=AutoConfig.from_pretrained(model_id,revision=revision,trust_remote_code=False)
    sha=getattr(cfg,"_commit_hash",None)
    if not sha:
        if revision and len(revision)==40 and all(c in "0123456789abcdef" for c in revision):
            sha=revision
        else:
            from huggingface_hub import HfApi
            sha=HfApi().model_info(model_id,revision=revision).sha
    if not sha:raise RuntimeError("could not pin teacher revision")
    tok=AutoTokenizer.from_pretrained(model_id,revision=sha,trust_remote_code=False)
    def load():
        return freeze(AutoModelForCausalLM.from_pretrained(model_id,revision=sha,
            dtype=dtype,trust_remote_code=False).to(device))
    teacher,student=load(),load()
    tb,sb=backbone(teacher),backbone(student)
    if len(tb.layers)!=len(sb.layers):raise RuntimeError("model layout mismatch")
    if len(tb.layers)!=24:raise RuntimeError("expected Qwen3.5-2B 24-layer text model")
    recurrent=[i for i,l in enumerate(tb.layers) if hasattr(l,"linear_attn")]
    if len(recurrent)!=18:raise RuntimeError(f"expected 18 recurrent layers, got {len(recurrent)}")
    meta={"model":model_id,"revision":sha,"transformers":transformers.__version__,
        "native":False,"parameters":sum(p.numel() for p in teacher.parameters()),
        "gpu":torch.cuda.get_device_name(device),"dtype":str(dtype)}
    return teacher,student,tok,meta,recurrent


def corpus(tok,split,count,context,seed):
    """Separate official WikiText train/validation/test splits; contiguous windows."""
    from datasets import load_dataset
    ds=load_dataset("Salesforce/wikitext","wikitext-103-raw-v1",split=split)
    # Select a deterministic shuffled pool of documents, then obtain disjoint windows.
    rng=random.Random(seed)
    indices=list(range(len(ds)))
    rng.shuffle(indices)
    windows=[];buf=[];seen=set()
    for i in indices:
        text=ds[i]["text"]
        if not text.strip():continue
        buf.extend(tok.encode(text+"\n",add_special_tokens=False))
        while len(buf)>=context+1:
            win=buf[:context+1];del buf[:context+1]
            key=tuple(win)
            if key in seen:continue
            seen.add(key);windows.append(torch.tensor([win],dtype=torch.long))
            if len(windows)==count:return windows
    raise RuntimeError(f"insufficient {split} corpus windows")


def logits(model,x,keep,cache=None,use_cache=False):
    return model(input_ids=x,logits_to_keep=keep,past_key_values=cache,use_cache=use_cache)


@torch.no_grad()
def heldout(model,windows,device,keep):
    nll=correct=n=0
    model.eval()
    for w in windows:
        w=w.to(device);x=w[:,:-1];y=w[:,1:][:,-keep:]
        z=logits(model,x,keep).logits.float()
        if not torch.isfinite(z).all():raise FloatingPointError("nonfinite held-out logits")
        nll+=float(F.cross_entropy(z.reshape(-1,z.shape[-1]),y.flatten(),reduction="sum"))
        correct+=int((z.argmax(-1)==y).sum());n+=y.numel()
    return {"nll":nll/n,"perplexity":math.exp(min(nll/n,80)),"token_accuracy":correct/n,"tokens":n}


def relative_gate(base,now,ratio):
    # NLL increase constrained in perplexity space; not a statistical equivalence test.
    return math.isfinite(now["nll"]) and math.isfinite(base["nll"]) and now["nll"]-base["nll"] <= math.log(ratio)


def _finite(value):
    return value if math.isfinite(value) else None


def _relative_rms(ref,got):
    ref,got=ref.float(),got.float()
    return float((got-ref).square().mean().sqrt()/ref.square().mean().sqrt().clamp_min(1e-6))


@torch.no_grad()
def cache_audit(model,windows,device,dtype):
    """Fixed numerical gate; report every failing token and preserve diagnostics."""
    checks=[]
    limit=.025 if dtype==torch.bfloat16 else .003
    for wi,w in enumerate(windows[:2]):
        x=w[:,:min(12,w.shape[1]-1)].to(device)
        prefix=x[:,:-4]
        out=logits(model,prefix,1,use_cache=True)
        for t in range(prefix.shape[1]-1,x.shape[1]):
            if t>=prefix.shape[1]:
                out=logits(model,x[:,t:t+1],1,out.past_key_values,True)
            ref=logits(model,x[:,:t+1],1).logits.float()
            got=out.logits.float()
            error=(got-ref).abs()
            rms=_relative_rms(ref,got)
            top=ref.topk(2,dim=-1).values
            same=bool(torch.equal(ref.argmax(-1),got.argmax(-1)))
            margin=float((top[...,0]-top[...,1]).min())
            maximum=float(error.max())
            finite=math.isfinite(rms) and math.isfinite(maximum) and math.isfinite(margin)
            passed=finite and rms<=limit and (same or margin<=2*maximum)
            checks.append({"window":wi,"position":t,"prefix_tokens":prefix.shape[1],
                "rms_relative":_finite(rms),"max_abs":_finite(maximum),"top1_equal":same,
                "reference_margin":_finite(margin),"reference_top1":int(ref.argmax(-1).item()),
                "cached_top1":int(got.argmax(-1).item()),"passed":passed})
    failures=[c for c in checks if not c["passed"]]
    report={"passed":not failures,"all_top1_equal":all(c["top1_equal"] for c in checks),
        "rms_limit":limit,"failed_checks":len(failures),"total_checks":len(checks),
        "max_relative_rms":max((c["rms_relative"] for c in checks if c["rms_relative"] is not None),default=None),
        "checks":checks}
    print(f"Cache audit: {len(checks)-len(failures)}/{len(checks)} passed; max relative RMS={report['max_relative_rms']} (limit {limit})",flush=True)
    if failures:print(f"First cache failure: {failures[0]}",flush=True)
    return report


@torch.no_grad()
def trace_cache_failure(model,windows,device,audit):
    """Locate where divergence grows; no model alteration or gate override."""
    first=next((c for c in audit["checks"] if not c["passed"]),None)
    if first is None:return []
    x=windows[first["window"]][:,:first["position"]+1].to(device)
    prefix=first["prefix_tokens"];t=first["position"]
    modules=[(f"layer-{i}",layer) for i,layer in enumerate(backbone(model).layers)]
    modules.extend((f"layer-{i}-{name}",m) for i,name,m in replaced(model))
    current={};hooks=[]
    def hook(name):
        def save(_m,_args,out):
            val=out[0] if isinstance(out,tuple) else out
            if torch.is_tensor(val):current[name]=val[:,-1].detach().float().clone()
        return save
    try:
        for name,m in modules:hooks.append(m.register_forward_hook(hook(name)))
        logits(model,x,1)
        ref=dict(current);current.clear()
        out=logits(model,x[:,:prefix],1,use_cache=True)
        for i in range(prefix,t+1):
            current.clear();out=logits(model,x[:,i:i+1],1,out.past_key_values,True)
        rows=[{"module":name,"rms_relative":_finite(_relative_rms(ref[name],current[name])),
               "max_abs":_finite(float((ref[name]-current[name]).abs().max()))}
              for name,_ in modules if name in ref and name in current]
        return rows
    finally:
        for h in hooks:h.remove()


def capture(teacher,layer,name,window,device):
    pair=[]
    mod=getattr(backbone(teacher).layers[layer],name)
    def hook(_module,args,kwargs,out):
        x=args[0] if args else kwargs.get("hidden_states")
        if x is None:raise RuntimeError("missing teacher module input")
        pair.append((x.detach(),out.detach()))
    h=mod.register_forward_hook(hook,with_kwargs=True)
    try:
        with torch.no_grad():backbone(teacher)(input_ids=window[:,:-1].to(device),use_cache=False)
    finally:h.remove()
    if len(pair)!=1:raise RuntimeError("teacher module was not called exactly once")
    return pair[0]


def construct(old,name,k,rank,precision="native"):
    return SpectralMLP(old,k,precision) if name=="mlp" else NativeDeltaSpectral(old,k,rank,precision)


def train_local(teacher,student,index,name,windows,a,steps,*,k=None,rank=None,precision=None):
    layer=backbone(student).layers[index]
    old=getattr(layer,name)
    ref=getattr(backbone(teacher).layers[index],name)
    candidate=construct(ref,name,k or a.k,rank or a.rank,precision or a.selected_precision)
    if not steps:
        setattr(layer,name,freeze(candidate));return old,{"steps":0}
    candidate.float().requires_grad_(True).train()
    opt=torch.optim.AdamW(candidate.parameters(),lr=a.local_lr,weight_decay=.01)
    started=time.monotonic();losses=[]
    for step in range(steps):
        x,y=capture(teacher,index,name,windows[step%len(windows)],a.device)
        opt.zero_grad(set_to_none=True)
        pred=candidate(x)
        loss=(pred.float()-y.float()).square().mean()/y.float().square().mean().clamp_min(1e-8)
        if not torch.isfinite(loss):raise FloatingPointError(f"nonfinite local loss at {index}/{name}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(candidate.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        losses.append(float(loss.detach()))
        if step==0 or (step+1)%max(1,steps//4)==0 or step+1==steps:
            print(f"Layer {index+1:02d} {name} | {step+1}/{steps} loss={losses[-1]:.5f} ETA={(steps-step-1)*(time.monotonic()-started)/(step+1):.0f}s",flush=True)
    del opt
    candidate.zero_grad(set_to_none=True)
    setattr(layer,name,freeze(candidate.to(a.torch_dtype)))
    return old,{"steps":steps,"first_loss":losses[0],"last_loss":losses[-1],
        "seconds":time.monotonic()-started}


def train_logits(teacher,student,windows,a,steps):
    mods=replaced(student)
    if not mods:return [],{"steps":0}
    # Conservative trainable budget to keep the 2B pair on a 24GB GPU.
    indices=sorted({i for i,_,_ in mods})[-a.e2e_layers:]
    chosen=[(i,name,m) for i,name,m in mods if i in indices]
    rollback=[(m,{k:v.detach().cpu().clone() for k,v in m.state_dict().items()}) for _,_,m in chosen]
    params=[]
    for _,_,m in chosen:
        m.float().requires_grad_(True)
        params.extend(m.parameters())
    opt=torch.optim.AdamW(params,lr=a.logit_lr,weight_decay=.01)
    started=time.monotonic();losses=[]
    for step in range(steps):
        w=windows[step%len(windows)].to(a.device);x=w[:,:-1];keep=min(a.keep,x.shape[1])
        y=w[:,1:][:,-keep:]
        with torch.no_grad():t=logits(teacher,x,keep).logits.float()
        opt.zero_grad(set_to_none=True)
        s=logits(student,x,keep).logits.float()
        temp=a.temperature
        kl=F.kl_div((s/temp).log_softmax(-1),(t/temp).log_softmax(-1),log_target=True,reduction="sum")/y.numel()*temp**2
        ce=F.cross_entropy(s.reshape(-1,s.shape[-1]),y.flatten())
        loss=.8*kl+.2*ce
        if not torch.isfinite(loss):raise FloatingPointError("nonfinite logit distillation loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step()
        losses.append(float(loss.detach()))
        if step==0 or (step+1)%max(1,steps//10)==0 or step+1==steps:
            print(f"Logit KD {step+1}/{steps} loss={losses[-1]:.5f} ETA={(steps-step-1)*(time.monotonic()-started)/(step+1):.0f}s",flush=True)
    del opt
    for _,_,m in chosen:
        m.zero_grad(set_to_none=True);freeze(m.to(a.torch_dtype))
    return rollback,{"steps":steps,"first_loss":losses[0],"last_loss":losses[-1],
        "trainable_layers":indices,"parameters":sum(p.numel() for p in params),"seconds":time.monotonic()-started}


@torch.no_grad()
def smoke(teacher,student,tok,rec,a):
    # No dataset or benchmark downloads until operator/caching/backward tests pass.
    words=["Artificial intelligence is a rapidly developing field. Researchers study language models and their behaviour.",
           "The mathematical model describes a sequence of observations and explains the relationship between variables."]
    windows=[torch.tensor([tok.encode(w*4,add_special_tokens=False)[:33]]) for w in words]
    report={"status":"running","attempts":[]}
    def persist():write_json(a.output/"smoke.json",report)
    try:
        report["teacher_cache"]=cache_audit(teacher,windows,a.device,a.torch_dtype)
        persist()
        if not report["teacher_cache"]["passed"]:raise RuntimeError("teacher cache numerical audit failed")
        i=0;base=backbone(student);rot=base.rotary_emb
        old1=base.layers[i].mlp;old2=base.layers[rec[0]].linear_attn
        full=construct(old1,"mlp",8,a.rank,"native")
        x,y=capture(teacher,i,"mlp",windows[0],a.device)
        pred=full(x.float() if a.torch_dtype==torch.float32 else x)
        err=_relative_rms(y,pred)
        del full,x,y,pred
        report["full_rank_mlp_relative_rms"]=_finite(err);persist()
        if not math.isfinite(err) or err>(.035 if a.torch_dtype==torch.bfloat16 else .003):
            raise RuntimeError(f"full-rank spectral MLP audit failed: {err}")
        max_rank=min(old2.head_k_dim,old2.head_v_dim)
        modes=["native","fp32"] if a.operator_precision=="auto" and a.torch_dtype==torch.bfloat16 else [
            "native" if a.operator_precision=="auto" else a.operator_precision]
        # First reproduce requested geometry, then a conservative compatibility
        # configuration. Stage gates still start at the requested K/rank.
        settings=list(dict.fromkeys([(p,a.k,a.rank) for p in modes]+[(p,8,max_rank) for p in modes[::-1]]))
        for precision,k,rank in settings:
            a.selected_precision=precision
            attempt={"precision":precision,"k":k,"rank":rank,"status":"running"}
            report["attempts"].append(attempt);persist()
            print(f"Smoke candidate: precision={precision} K={k}/8 rank={rank}",flush=True)
            try:
                with torch.enable_grad():
                    _,attempt["ffn_backward"]=train_local(teacher,student,i,"mlp",windows,a,1,k=k,rank=rank)
                    _,attempt["delta_backward"]=train_local(teacher,student,rec[0],"linear_attn",windows,a,1,k=k,rank=rank)
                    rollback,attempt["logit_backward"]=train_logits(teacher,student,windows,a,1)
                audit=cache_audit(student,windows,a.device,a.torch_dtype)
                attempt["post_kd_cache"]=audit;persist()
                attempt["logit_kd_status"]="passed" if audit["passed"] else "rejected"
                if not audit["passed"] and rollback:
                    # Backward success is separate from cache parity. Revert
                    # the experimental KD step and check the locally distilled
                    # candidate before changing its arithmetic or geometry.
                    try:attempt["post_kd_layer_trace"]=trace_cache_failure(student,windows,a.device,audit)
                    except Exception as e:attempt["trace_error"]=repr(e)
                    for m,state in rollback:m.load_state_dict(state)
                    print("Smoke: post-KD cache failed; checking pre-KD candidate after rollback",flush=True)
                    audit=cache_audit(student,windows,a.device,a.torch_dtype)
                    attempt["pre_kd_cache"]=audit
                del rollback
                attempt["candidate_cache"]=audit;persist()
                if not audit["passed"]:
                    try:attempt["layer_trace"]=trace_cache_failure(student,windows,a.device,audit)
                    except Exception as e:attempt["trace_error"]=repr(e)
                    attempt["status"]="rejected";persist()
                    continue
                base.rotary_emb=IdentityRotary(rot)
                pa=cache_audit(student,windows,a.device,a.torch_dtype)
                attempt["positionless_cache"]=pa;persist()
                if not pa["passed"]:
                    try:attempt["positionless_layer_trace"]=trace_cache_failure(student,windows,a.device,pa)
                    except Exception as e:attempt["positionless_trace_error"]=repr(e)
                    attempt["positionless_status"]="rejected";persist()
                else:attempt["positionless_status"]="passed"
                # RoPE removal is an optional ablation, independently gated.
                # Failure does not invalidate the with-RoPE model.
                attempt["status"]="passed";report["status"]="passed"
                report["candidate_cache"]=audit;report["positionless_cache"]=pa
                report["selected_precision"]=precision;report["smoke_geometry"]={"k":k,"rank":rank}
                persist();return report
            finally:
                base.rotary_emb=rot
                setattr(base.layers[i],"mlp",old1)
                setattr(base.layers[rec[0]],"linear_attn",old2)
                gc.collect()
                if torch.cuda.is_available():torch.cuda.empty_cache()
        raise RuntimeError("replacement cache audit failed for all precision/geometry attempts; see smoke.json")
    except BaseException as e:
        report["status"]="failed";report["error"]=repr(e);persist();raise


@torch.no_grad()
def speed(model,windows,a):
    times=[];digests=[];peaks=[];increments=[]
    model.eval()
    def generate(w,n):
        x=w[:,:min(32,w.shape[1]-1)].to(a.device)
        out=logits(model,x,1,use_cache=True)
        result=[]
        for i in range(n):
            t=out.logits[:,-1].argmax(dim=-1,keepdim=True);result.append(t)
            if i+1<n:out=logits(model,t,1,out.past_key_values,True)
        return torch.cat(result,dim=1)
    generate(windows[0],8)
    for i,w in enumerate(windows[:a.prompts]):
        hashes=[]
        for j in range(a.repeats):
            torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();resident=torch.cuda.memory_allocated()
            started=time.perf_counter();out=generate(w,a.tokens);torch.cuda.synchronize()
            times.append(time.perf_counter()-started);peaks.append(torch.cuda.max_memory_allocated());increments.append(max(0,peaks[-1]-resident))
            hashes.append(hashlib.sha256(out.cpu().numpy().tobytes()).hexdigest())
        digests.append(hashes)
        print(f"GPU decode {i+1}/{min(a.prompts,len(windows))} | {len(times)*a.tokens/sum(times):.2f} tok/s",flush=True)
    return {"tokens_per_second":len(times)*a.tokens/sum(times),"generated_tokens":len(times)*a.tokens,
        "seconds":sum(times),"individual_seconds":times,"peak_cuda_bytes":max(peaks),"peak_incremental_cuda_bytes":max(increments),
        "memory_note":"absolute peak includes co-resident teacher and candidate",
        "repeat_stable":all(len(set(h))==1 for h in digests),"digests":digests}


def save_patch(student,meta,path):
    entries=[]
    for i,name,m in replaced(student):
        entries.append({"layer":i,"name":name,"k":m.gate_proj.k if name=="mlp" else m.qkv.k,
                        "rank":getattr(m,"rank",None),"precision":m.precision,"state":{k:v.detach().cpu() for k,v in m.state_dict().items()}})
    tmp=path.with_suffix(".tmp")
    estimated=sum(v.numel()*v.element_size() for e in entries for v in e["state"].values())
    if shutil.disk_usage(path.parent).free<estimated+64*1024**2:
        raise OSError("insufficient free filesystem space for candidate patch")
    try:
        torch.save({"format":"aslm-v14-patch-v1","teacher":meta,"entries":entries},tmp)
        tmp.replace(path)
    finally:
        if tmp.exists():tmp.unlink()


def load_patch(model,path,revision):
    patch=torch.load(path,map_location="cpu",weights_only=True)
    if patch["format"]!="aslm-v14-patch-v1" or patch["teacher"]["revision"]!=revision:
        raise ValueError("patch format or pinned teacher revision mismatch")
    for e in patch["entries"]:
        layer=backbone(model).layers[e["layer"]]
        m=construct(getattr(layer,e["name"]),e["name"],e["k"],e["rank"] or 64,e.get("precision","native"))
        m.load_state_dict(e["state"],strict=True)
        setattr(layer,e["name"],freeze(m))
    return model


def quality(model,tok,meta,manifest,a,name):
    args=SimpleNamespace(manifest=str(manifest),max_context=a.max_context,max_gen=a.max_gen,
        threads=4,dtype=a.dtype,device=a.device,engine="reference",resume=False,output=str(a.output/name),
        fewshot=0,checkpoint=None,model=meta["model"])
    rc=evaluate(args,loaded=(model,tok,meta))
    result=json.loads(Path(args.output).read_text())
    if rc!=0:raise RuntimeError(f"incomplete independent quality evaluation: {name}")
    return result


def compare_quality(ref,cand,tolerance):
    rows={}
    for name in CORE:
        r=ref["benchmarks"][name];c=cand["benchmarks"][name]
        key="prompt_level_strict_acc,none" if name=="IFEval" else "acc,none"
        if key not in r["metrics"] or key not in c["metrics"]:
            raise RuntimeError(f"missing primary metric for {name}: {key}")
        if r["sample_id"]!=c["sample_id"]:raise RuntimeError("unmatched evaluation samples")
        rows[name]={"teacher":r["metrics"][key],"candidate":c["metrics"][key],
            "delta":c["metrics"][key]-r["metrics"][key],"samples":r["samples"]}
    mean=sum(v["delta"] for v in rows.values())/len(rows)
    return {"benchmarks":rows,"mean_delta":mean,"passed":mean>=-tolerance and all(v["delta"]>=-tolerance for v in rows.values()),
        "tolerance_absolute":tolerance,"interpretation":"screening margin, not statistical equivalence"}


def campaign(a):
    a.output=Path(a.output);a.output.mkdir(parents=True,exist_ok=True)
    if not torch.cuda.is_available():raise RuntimeError("V14 requires a real CUDA GPU")
    a.torch_dtype=getattr(torch,a.dtype)
    torch.manual_seed(a.seed);torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    status={"version":"0.14.2","status":"running","stage":"load","stages":{}}
    def update(stage,state,**data):
        status["stage"]=stage;status["stages"][stage]={"status":state,**data}
        write_json(a.output/"status.json",status);print(stage,state, data if state!="passed" else "",flush=True)
    try:
        update("smoke","running")
        teacher,student,tok,meta,rec=load_pair(a.model,a.revision,a.torch_dtype,a.device)
        status["teacher"]=meta
        report=smoke(teacher,student,tok,rec,a)
        write_json(a.output/"smoke.json",report)
        update("smoke","passed",report="smoke.json",precision=a.selected_precision,geometry=report["smoke_geometry"])
        gc.collect();torch.cuda.empty_cache()
        if a.smoke_only:
            status["status"]="passed";write_json(a.output/"status.json",status);return
        update("data","running")
        train=corpus(tok,"train",a.train_windows,a.context,a.seed)
        val=corpus(tok,"validation",a.screen_windows,a.context,a.seed+1)
        test=corpus(tok,"test",a.confirm_windows,a.context,a.seed+2)
        update("data","passed",train_windows=len(train),validation_windows=len(val),test_windows=len(test))
        baseline=heldout(teacher,val,a.device,a.keep)
        status["baseline_screen"]=baseline
        # Gate every increment; failed increments are rolled back in their entirety.
        def step_group(name,indices,attr,steps):
            update(name,"running",layers=indices)
            attempts=[]
            # Rejected compression is retried conservatively, never counted as a pass.
            rank=a.rank
            if attr=="mlp":
                settings=[(k,rank,steps if k<8 else 0) for k in range(a.k,9)]
            else:
                teacher_mixer=getattr(backbone(teacher).layers[indices[0]],attr)
                max_rank=min(teacher_mixer.head_k_dim,teacher_mixer.head_v_dim)
                settings=list(dict.fromkeys([(a.k,rank,steps),(max(a.k,7),max_rank,steps),(8,max_rank,steps)]))
            for k,rank,nsteps in settings:
                print(f"{name}: trying K={k}/8 rank={rank} steps={nsteps}",flush=True)
                backups=[];logs=[]
                for i in indices:
                    old,m=train_local(teacher,student,i,attr,train,a,nsteps,k=k,rank=rank)
                    backups.append((i,old));logs.append({"layer":i,**m})
                metric=heldout(student,val,a.device,a.keep)
                audit=cache_audit(student,val,a.device,a.torch_dtype)
                precision=a.selected_precision
                if not audit["passed"] and a.operator_precision=="auto" and precision=="native" and a.torch_dtype==torch.bfloat16:
                    # Re-evaluate the exact trained weights with FP32 arithmetic.
                    # Both quality and cache tests must pass in the chosen mode.
                    attempts.append({"k":k,"rank":rank,"precision":precision,"metric":metric,"cache":audit,"training":logs,"passed":False})
                    precision="fp32"
                    for i in indices:getattr(backbone(student).layers[i],attr).precision=precision
                    metric=heldout(student,val,a.device,a.keep)
                    audit=cache_audit(student,val,a.device,a.torch_dtype)
                passed=relative_gate(baseline,metric,a.max_ppl_ratio) and audit["passed"]
                attempts.append({"k":k,"rank":rank,"precision":precision,"metric":metric,"cache":audit,"training":logs,"passed":passed})
                if passed:
                    update(name,"passed",layers=indices,k=k,rank=rank,precision=precision,metric=metric,cache=audit,attempts=attempts)
                    gc.collect();torch.cuda.empty_cache()
                    return True
                for i,old in backups:setattr(backbone(student).layers[i],attr,old)
                print(f"{name}: rejected K={k}/8 rank={rank}; restored previous model",flush=True)
                del backups
                gc.collect();torch.cuda.empty_cache()
            update(name,"rejected",layers=indices,metric=metric,cache=audit,attempts=attempts)
            return False
        accepted=0
        # Front-to-back progression: one, four, eight, then all 24.
        for n in (1,4,8,len(backbone(student).layers)):
            name=f"ffn-{n}"
            if not step_group(name,list(range(accepted,n)),"mlp",a.local_steps):
                for later in (4,8,24):
                    if later>n:update(f"ffn-{later}","blocked",reason=f"{name} rejected")
                break
            accepted=n
        # Native mixer experiment on best quality-gated FFN model (or teacher if none).
        if step_group("delta-1",rec[:1],"linear_attn",a.delta_steps):
            step_group("delta-18",rec[1:],"linear_attn",a.delta_steps)
        else:update("delta-18","blocked",reason="delta-1 rejected")
        update("logit-kd","running")
        rollback,details=train_logits(teacher,student,train,a,a.logit_steps)
        if rollback:
            metric=heldout(student,val,a.device,a.keep)
            audit=cache_audit(student,val,a.device,a.torch_dtype)
            ok=relative_gate(baseline,metric,a.max_ppl_ratio) and audit["passed"]
            if not ok:
                for m,state in rollback:m.load_state_dict(state)
            update("logit-kd","passed" if ok else "rejected",metric=metric,cache=audit,training=details)
            del rollback
        else:update("logit-kd","blocked",reason="no accepted replacement")
        model_changes=[{"layer":i,"operator":name,"k":m.gate_proj.k if name=="mlp" else m.qkv.k,
                        "rank":getattr(m,"rank",None),"precision":m.precision} for i,name,m in replaced(student)]
        status["accepted_replacements"]=model_changes
        status["candidate_parameters"]=sum(p.numel() for p in student.parameters())
        update("save","running")
        save_patch(student,meta,a.output/"candidate-patch.pt")
        update("save","passed",file="candidate-patch.pt",bytes=(a.output/"candidate-patch.pt").stat().st_size)
        # Positionless is a separate ablation, never silently promoted.
        update("positionless","running")
        base=backbone(student);rot=base.rotary_emb
        base.rotary_emb=IdentityRotary(rot)
        try:
            pm=heldout(student,val,a.device,a.keep)
            pa=cache_audit(student,val,a.device,a.torch_dtype)
        finally:base.rotary_emb=rot
        update("positionless","passed" if pa["passed"] and relative_gate(baseline,pm,a.max_ppl_ratio) else "rejected",metric=pm,cache=pa)
        update("independent-quality","running")
        manifest=a.output/"confirmation-manifest.json"
        m=make_manifest(list(CORE),a.limit,a.seed+1000,str(manifest),a.exclude_manifest)
        validate_manifest(m)
        if any(r["status"]!="ready" or r["samples"]!=a.limit for r in m["benchmarks"].values()):
            raise RuntimeError("independent Fast50 manifest incomplete")
        ref=quality(teacher,tok,meta,manifest,a,"teacher-quality.json")
        ci={**meta,"model":"ASLM-v14-Qwen-derived","parameters":status["candidate_parameters"],"replacements":model_changes}
        cand=quality(student,tok,ci,manifest,a,"candidate-quality.json")
        qc=compare_quality(ref,cand,a.quality_tolerance)
        # Evaluate the unadapted no-RoPE ablation on the same independent manifest.
        if pa["passed"]:
            base.rotary_emb=IdentityRotary(rot)
            try:
                pos=quality(student,tok,{**ci,"model":"ASLM-v14-positionless"},manifest,a,"positionless-quality.json")
                qp=compare_quality(ref,pos,a.quality_tolerance)
            finally:base.rotary_emb=rot
        else:qp={"passed":False,"reason":"cache audit failed"}
        update("independent-quality","passed" if qc["passed"] and model_changes else "rejected",candidate=qc,positionless=qp)
        update("independent-speed","running")
        ref_lm=heldout(teacher,test,a.device,a.keep);cand_lm=heldout(student,test,a.device,a.keep)
        # Interleaved model order across prompts is not required for correctness;
        # use fixed prompt lengths, same physical GPU and repeated synchronized timings.
        ref_speed=speed(teacher,test,a);cand_speed=speed(student,test,a)
        parity=cache_audit(student,test,a.device,a.torch_dtype)
        if pa["passed"]:
            base.rotary_emb=IdentityRotary(rot)
            try:pos_speed=speed(student,test,a);pos_lm=heldout(student,test,a.device,a.keep)
            finally:base.rotary_emb=rot
        else:pos_speed=pos_lm=None
        ratio=cand_speed["tokens_per_second"]/ref_speed["tokens_per_second"]
        eligible=bool(model_changes and qc["passed"] and relative_gate(ref_lm,cand_lm,a.max_ppl_ratio)
                      and parity["passed"] and ref_speed["repeat_stable"] and cand_speed["repeat_stable"])
        final={"teacher_lm":ref_lm,"candidate_lm":cand_lm,"positionless_lm":pos_lm,
            "teacher_speed":ref_speed,"candidate_speed":cand_speed,"positionless_speed":pos_speed,
            "speedup":ratio,"candidate_cache":parity,"eligible_for_quality_preserving_speed_claim":eligible,
            "two_x_achieved":eligible and ratio>=2,"independent_quality":qc,"positionless_quality":qp,
            "accepted_replacements":model_changes}
        write_json(a.output/"summary.json",final)
        update("independent-speed","passed",speedup=ratio,eligible=eligible)
        status["status"]="completed" if eligible else "completed_not_qualified"
        write_json(a.output/"status.json",status)
    except BaseException as e:
        status["status"]="failed";status["error"]=repr(e)
        if status["stage"] in status["stages"]:status["stages"][status["stage"]]["status"]="failed"
        write_json(a.output/"status.json",status)
        raise


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",default="Qwen/Qwen3.5-2B");p.add_argument("--revision",default="main")
    p.add_argument("--device",default="cuda:0");p.add_argument("--dtype",choices=["bfloat16","float32"],default="bfloat16")
    p.add_argument("--output",required=True);p.add_argument("--smoke-only",action="store_true")
    p.add_argument("--exclude-manifest");p.add_argument("--seed",type=int,default=42)
    p.add_argument("--k",type=int,default=6);p.add_argument("--rank",type=int,default=64)
    p.add_argument("--operator-precision",choices=["auto","native","fp32"],default="auto")
    p.add_argument("--context",type=int,default=128);p.add_argument("--keep",type=int,default=16)
    p.add_argument("--train-windows",type=int,default=256);p.add_argument("--screen-windows",type=int,default=16)
    p.add_argument("--confirm-windows",type=int,default=50)
    p.add_argument("--local-steps",type=int,default=100);p.add_argument("--delta-steps",type=int,default=150)
    p.add_argument("--logit-steps",type=int,default=100);p.add_argument("--e2e-layers",type=int,default=1)
    p.add_argument("--local-lr",type=float,default=3e-4);p.add_argument("--logit-lr",type=float,default=1e-4)
    p.add_argument("--temperature",type=float,default=2.);p.add_argument("--max-ppl-ratio",type=float,default=1.10)
    p.add_argument("--quality-tolerance",type=float,default=.04);p.add_argument("--limit",type=int,default=50)
    p.add_argument("--max-context",type=int,default=2048);p.add_argument("--max-gen",type=int,default=256)
    p.add_argument("--tokens",type=int,default=128);p.add_argument("--prompts",type=int,default=5);p.add_argument("--repeats",type=int,default=3)
    a=p.parse_args()
    if (not a.device.startswith("cuda") or not 1<=a.k<=8 or a.rank%8 or a.rank<8
        or not 1<=a.keep<=a.context or a.context<16 or a.max_context<=a.max_gen
        or min(a.train_windows,a.screen_windows,a.confirm_windows,a.local_steps,a.delta_steps,a.logit_steps,
               a.e2e_layers,a.limit,a.tokens,a.prompts,a.repeats,a.max_gen)<1
        or a.prompts>a.confirm_windows or a.screen_windows<2 or a.confirm_windows<2
        or a.max_ppl_ratio<1 or not 0<=a.quality_tolerance<=1 or min(a.local_lr,a.logit_lr,a.temperature)<=0):
        p.error("invalid V14 settings")
    campaign(a)


if __name__=="__main__":main()
