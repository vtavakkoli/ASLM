"""V15: activation-weighted FFN replacement, sequential distillation, GPU gates."""
import argparse
import gc
import json
import math
from pathlib import Path
import random
import shutil
import statistics
import time

import torch
from torch.nn import functional as F
from .v14_campaign import (load_pair, freeze, heldout, relative_gate, cache_audit,
    speed, quality, compare_quality, logits, construct)
from .v14_ops import backbone
from .v13_protocol import CORE, write_json
from .v13_tasks import make_manifest, validate_manifest
from .v15_ops import AdaptiveFFN, block_cov, schedule, count_params, basis_penalty


def cleanup():
    gc.collect()
    torch.cuda.empty_cache()


def relative_rms(ref, out):
    r, o = ref.float(), out.float()
    return float((r-o).square().mean().sqrt()/r.square().mean().sqrt().clamp_min(1e-8))


def snapshot(module):
    return {n:p.detach().cpu().clone() for n,p in module.state_dict().items()}


def converted(model):
    return [(i,l.mlp) for i,l in enumerate(backbone(model).layers) if isinstance(l.mlp,AdaptiveFFN)]


def set_precision():
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    # FP32 accumulation for BF16 GEMM, including batched projection.
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False


def windows(tok, split, count, context, seed):
    """Sample contiguous windows from official train/validation/test splits.
    Randomize *starting rows*, not the order of consecutive text inside windows."""
    from datasets import load_dataset
    ds = load_dataset("Salesforce/wikitext","wikitext-103-raw-v1",split=split)
    rng = random.Random(seed)
    starts = list(range(len(ds)))
    rng.shuffle(starts)
    taken, seen, out = set(), set(), []
    for i in starts:
        if i in taken or not ds[i]["text"].strip(): continue
        buf, used = [], []
        for j in range(i,min(i+128,len(ds))):
            if j in taken: break
            used.append(j)
            buf.extend(tok.encode(ds[j]["text"]+"\n",add_special_tokens=False))
            if len(buf)>=context+1: break
        if len(buf)<context+1: continue
        offset = rng.randrange(len(buf)-context)
        seq = tuple(buf[offset:offset+context+1])
        if seq in seen: continue
        taken.update(used); seen.add(seq)
        out.append(torch.tensor([seq],dtype=torch.long))
        if len(out)==count: return out
    raise RuntimeError(f"insufficient disjoint {split} windows: {len(out)}/{count}")


def extra_windows(tok,count,context,seed):
    """Optional bounded streaming FineWeb-Edu; never download an entire shard corpus."""
    from datasets import load_dataset
    ds=load_dataset("HuggingFaceFW/fineweb-edu","sample-10BT",split="train",streaming=True)
    ds=ds.shuffle(seed=seed,buffer_size=256)
    out=[];seen=set()
    for doc in ds:
        seq=tok.encode(doc["text"][:max(4096,context*12)],add_special_tokens=False)
        for start in range(0,len(seq)-context,context+1):
            key=tuple(seq[start:start+context+1])
            if key not in seen:
                seen.add(key);out.append(torch.tensor([key],dtype=torch.long))
            if len(out)==count:return out
    raise RuntimeError("FineWeb-Edu stream ended early")


class _Captured(Exception):
    pass


@torch.no_grad()
def capture_input(model, index, w, device):
    """Capture normalized FFN input and pre-FFN residual of the actual prefix.
    Short-circuit only after the actual model has executed all earlier layers."""
    layer=backbone(model).layers[index]
    values={}
    def residual(_m,args,kwargs):
        values["residual"]=(args[0] if args else kwargs["hidden_states"]).detach()
    def ffn(_m,args,kwargs):
        values["input"]=(args[0] if args else kwargs["hidden_states"]).detach()
        raise _Captured
    h1=layer.post_attention_layernorm.register_forward_pre_hook(residual,with_kwargs=True)
    h2=layer.mlp.register_forward_pre_hook(ffn,with_kwargs=True)
    try:
        try: backbone(model)(input_ids=w[:,:-1].to(device),use_cache=False)
        except _Captured: pass
    finally:
        h1.remove();h2.remove()
    if set(values)!={"input","residual"}:raise RuntimeError("unexpected Qwen FFN/residual layout")
    return values["input"],values["residual"]


@torch.no_grad()
def calibration(teacher,student,index,data,a):
    """Use current student prefix; match teacher function and actual teacher residual.
    Cache only bounded CPU activation windows, no teacher logits or full model copies."""
    old=backbone(teacher).layers[index].mlp
    ci=cd=None; rows=[]
    for j,w in enumerate(data):
        xs,rs=capture_input(student,index,w,a.device)
        xt,rt=capture_input(teacher,index,w,a.device)
        # Match the nonlinear MLP at the *student's* input as well as the aligned teacher stream.
        z=old.act_fn(old.gate_proj(xs))*old.up_proj(xs)
        y=old.down_proj(z)
        target=(old(xt).float()+rt.float()-rs.float()).to(y.dtype)
        if j < len(data)-a.local_holdout:
            c,d=block_cov(xs),block_cov(z)
            ci=c if ci is None else ci+c
            cd=d if cd is None else cd+d
        rows.append((xs.cpu(),y.cpu(),target.cpu()))
        if (j+1)%16==0 or j+1==len(data):
            print(f"Layer {index+1:02d} activation capture {j+1}/{len(data)}",flush=True)
    n=len(data)-a.local_holdout
    return ci/n,cd/n,rows[:n],rows[n:]


def loss_local(candidate,row,a):
    x,y,t=(v.to(a.device) for v in row)
    p=candidate(x).float()
    f=(p-y.float()).square().mean()/y.float().square().mean().clamp_min(1e-8)
    align=(p-t.float()).square().mean()/t.float().square().mean().clamp_min(1e-8)
    return (1-a.align_weight)*f+a.align_weight*align


@torch.no_grad()
def activation_error(candidate,rows,a):
    return statistics.mean(float(loss_local(candidate,row,a)) for row in rows)


def optimizer_for(modules,a,lr):
    weights=[]; bases=[]
    for m in modules:
        for name,p in m.named_parameters():
            if p.requires_grad:
                (bases if name.endswith(".basis") else weights).append(p)
    return torch.optim.AdamW([{"params":weights,"lr":lr},{"params":bases,"lr":lr*a.basis_lr_scale}],
                              weight_decay=0.0)


def apply_lr(opt,lr,a):
    opt.param_groups[0]["lr"]=lr
    opt.param_groups[1]["lr"]=lr*a.basis_lr_scale


def train_local(candidate,train,val,a,steps):
    """Select best local held-out activation loss (including initialization).
    Optimize FP32 master parameters, execute BF16 projections for BF16 campaign."""
    candidate.float().requires_grad_(True).train()
    start=activation_error(candidate,val,a)
    best=start;best_state=snapshot(candidate);best_step=0
    anchors={n:p.detach().float().clone() for n,p in candidate.named_parameters() if n.endswith(".basis")}
    opt=optimizer_for([candidate],a,a.lr_start)
    started=time.monotonic();last=None
    for step in range(steps):
        lr=schedule(step,steps,a.lr_start,a.lr_end)
        apply_lr(opt,lr,a);opt.zero_grad(set_to_none=True)
        loss=loss_local(candidate,train[step%len(train)],a)+a.basis_reg*basis_penalty(candidate,anchors)
        if not torch.isfinite(loss):raise FloatingPointError("nonfinite local distillation")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(candidate.parameters(),1.,error_if_nonfinite=True)
        opt.step();last=float(loss.detach())
        if (step+1)%max(1,steps//5)==0 or step+1==steps:
            metric=activation_error(candidate,val,a)
            if metric<best:
                best=metric;best_state=snapshot(candidate);best_step=step+1
            print(f"Local {step+1}/{steps} lr={lr:.2e} loss={last:.5f} heldout={metric:.5f} best={best:.5f} ETA={(steps-step-1)*(time.monotonic()-started)/(step+1):.0f}s",flush=True)
    candidate.load_state_dict(best_state)
    del opt,anchors,best_state
    candidate.zero_grad(set_to_none=True);freeze(candidate.to(a.torch_dtype))
    return {"start_loss":start,"last_train_loss":last,"best_validation_loss":best,
            "best_step":best_step,"steps":steps,"seconds":time.monotonic()-started,
            "first_lr":schedule(0,steps,a.lr_start,a.lr_end),"last_lr":a.lr_end}


@torch.no_grad()
def time_op(module,x,repeats):
    for _ in range(5):module(x)
    torch.cuda.synchronize()
    times=[]
    for _ in range(3):
        start=time.perf_counter()
        for _ in range(repeats):module(x)
        torch.cuda.synchronize()
        times.append((time.perf_counter()-start)*1000/repeats)
    return statistics.median(times)


@torch.no_grad()
def profile(old,candidate,rows,a):
    """Same GPU, same input/dtype, synchronized wall clock; validate fused vs compact.
    Fused is enabled only on single-token decode, only if faster and within tolerance."""
    full=rows[0][0].to(a.device)
    samples=[r[0][:,i:i+1].to(a.device) for r in rows[:3] for i in (0,-2)]
    x=samples[0]
    dense={"decode_ms":time_op(old,x,a.op_repeats),"prefill_ms":time_op(old,full,a.op_repeats)}
    candidate.set_backend("torch")
    compact={"decode_ms":time_op(candidate,x,a.op_repeats),"prefill_ms":time_op(candidate,full,a.op_repeats)}
    result={"dense":dense,"compact":compact,"selected":"torch","fused":{"status":"not_attempted"},
            "parameters_dense":count_params(old),"parameters_compact":count_params(candidate)}
    result["compact"]["relative_rms_vs_dense"]=relative_rms(old(full),candidate(full))
    refs=[candidate(s) for s in samples]
    if a.torch_dtype==torch.bfloat16 and not a.no_triton:
        best=compact["decode_ms"]
        for backend in ("triton-encode","triton"):
            try:
                candidate.set_backend(backend)
                errors=[relative_rms(r,candidate(s)) for r,s in zip(refs,samples)]
                maxerr=max(errors)
                fused={"status":"passed" if math.isfinite(maxerr) and maxerr<=a.fused_rms else "rejected",
                       "max_relative_rms":maxerr if math.isfinite(maxerr) else None}
                if fused["status"]=="passed":
                    fused["decode_ms"]=time_op(candidate,x,a.op_repeats)
                    if fused["decode_ms"]<best:
                        result["selected"]=backend;best=fused["decode_ms"]
                result[backend]=fused
            except Exception as exc:
                result[backend]={"status":"unavailable","error":repr(exc)[:600]}
                print(f"{backend} unavailable: {exc!r}",flush=True)
        result["fused"]=result["triton"]
    candidate.set_backend(result["selected"])
    result["selected_decode_speedup"]=dense["decode_ms"]/(result[result["selected"]]["decode_ms"] if result["selected"]!="torch" else compact["decode_ms"])
    return result


@torch.no_grad()
def prior_layer_profile(teacher,student,patch,rows,a,meta):
    """Isolate only actual K<8 FFNs from V14; ignore K8 and delta entries."""
    if not patch:return {"status":"not_supplied","reason":"V14 patch not supplied"}
    try:
        p=torch.load(patch,map_location="cpu",weights_only=True)
        if p["format"]!="aslm-v14-patch-v1" or p["teacher"]["revision"]!=meta["revision"]:
            return {"status":"skipped","reason":"V14 patch teacher revision mismatch"}
        entries=[e for e in p["entries"] if e["name"]=="mlp" and e["k"]<8]
        result={"status":"passed" if entries else "no_compressed_ffn","layers":[],
                "ignored_k8":sum(e["name"]=="mlp" and e["k"]==8 for e in p["entries"]),
                "ignored_non_ffn":sum(e["name"]!="mlp" for e in p["entries"])}
        for e in entries:
            i=e["layer"];old=backbone(teacher).layers[i].mlp
            x,_=capture_input(teacher,i,rows[0],a.device)
            cand=freeze(construct(old,"mlp",e["k"],e["rank"] or 64,e["precision"]))
            cand.load_state_dict(e["state"],strict=True)
            result["layers"].append({"layer":i,"k":e["k"],"precision":e["precision"],
                "dense_parameters":count_params(old),"compact_parameters":count_params(cand),
                "relative_rms":relative_rms(old(x),cand(x)),
                "dense_decode_ms":time_op(old,x[:,:1],a.op_repeats),
                "v14_decode_ms":time_op(cand,x[:,:1],a.op_repeats),
                "dense_prefill_ms":time_op(old,x,a.op_repeats),
                "v14_prefill_ms":time_op(cand,x,a.op_repeats)})
            del cand
        return result
    except Exception as exc:
        return {"status":"failed","error":repr(exc)[:600]}


def gate(base,current,metric,a):
    return relative_gate(base,metric,a.max_ppl_ratio) and relative_gate(current,metric,a.incremental_ppl_ratio)


def safe_audit(student,val,a):
    return cache_audit(student,val,a.device,a.torch_dtype)


def replace_layer(teacher,student,i,data,val,base,current,a,record,global_train,ranks):
    layer=backbone(student).layers[i];old=layer.mlp
    dense=backbone(teacher).layers[i].mlp
    ci,cd,local,check=calibration(teacher,student,i,data,a)
    for k in ranks:
        for method in a.methods:
            attempt={"k":k,"basis":method,"status":"running"}
            record["attempts"].append(attempt)
            write_json(a.output/"current-layer.json",record)
            print(f"Layer {i+1:02d}/24: {method} K{k}/8",flush=True)
            candidate=AdaptiveFFN(dense,ci,cd,k,method=method)
            attempt["initial_energy_proxy"]=candidate.initial_retention
            if count_params(candidate)>=count_params(dense):
                raise RuntimeError("non-compressive rank incorrectly selected")
            attempt["training"]=train_local(candidate,local,check,a,a.local_steps)
            layer.mlp=candidate
            accepted=False
            try:
                metric=heldout(student,val,a.device,a.keep)
                attempt["metric"]=metric
                if k==ranks[-1] and not gate(base,current,metric,a) and a.recovery_steps:
                    # Recovery is tested only on the most conservative compressed rank.
                    # Never train other accepted layers while deciding this replacement.
                    import copy
                    recovery=copy.copy(a);recovery.sync_steps=a.recovery_steps
                    recovery.sync_sweeps=1;recovery.sync_layers=1
                    attempt["recovery"]=[]
                    sync(teacher,student,global_train,val,base,current,recovery,attempt["recovery"],
                         only_indices={i},strict_improvement=False)
                    metric=heldout(student,val,a.device,a.keep)
                    attempt["post_recovery_metric"]=metric
                if gate(base,current,metric,a):
                    audit=safe_audit(student,val,a);attempt["cache"]=audit
                    if audit["passed"]:
                        attempt["profile"]=profile(dense,candidate,check,a)
                        # Numerical parity of the selected runtime, not only torch reference.
                        if candidate.backend!="torch":
                            fused_metric=heldout(student,val,a.device,a.keep)
                            fused_audit=safe_audit(student,val,a)
                            attempt["fused_model_audit"]=fused_audit
                            if not fused_audit["passed"] or not gate(base,current,fused_metric,a):
                                candidate.set_backend("torch")
                                attempt["profile"]["selected"]="torch"
                                attempt["profile"]["selected_decode_speedup"]=attempt["profile"]["dense"]["decode_ms"]/attempt["profile"]["compact"]["decode_ms"]
                                attempt["profile"]["fused_model_fallback"]=True
                        accepted=True;attempt["status"]="passed";record.update(status="passed",k=k,basis=method,metric=metric,backend=candidate.backend)
                        return metric
                attempt["status"]="rejected"
                write_json(a.output/"current-layer.json",record)
            finally:
                if not accepted:layer.mlp=old
            del candidate
            cleanup()
    if isinstance(old,AdaptiveFFN):
        record.update(status="retained_existing",k=old.k,basis=old.method,backend=old.backend,metric=current)
    else:
        record.update(status="dense_restored",metric=current)
    return current


def final_hidden(model,x,keep):
    hidden=[]
    def hook(_m,_args,out):hidden.append(out[:,-keep:])
    h=backbone(model).norm.register_forward_hook(hook)
    try:out=logits(model,x,keep).logits
    finally:h.remove()
    if len(hidden)!=1:raise RuntimeError("final norm hook did not fire")
    return out,hidden[0]


def sync(teacher,student,train,val,base,current,a,records,*,only_indices=None,strict_improvement=True,teacher_targets=None):
    """All converted FFNs participate via rotating end-to-end panels.
    Each panel is optimized on teacher KL + hidden alignment + next-token CE.
    No trainable dense weights or optimizer replica for the whole 2B model."""
    mods=[(i,m) for i,m in converted(student) if only_indices is None or i in only_indices]
    if not mods:return current
    panels=[mods[i:i+a.sync_layers] for i in range(0,len(mods),a.sync_layers)]
    total=len(panels)*a.sync_sweeps*a.sync_steps
    global_step=0;started=time.monotonic()
    for sweep in range(a.sync_sweeps):
        for panel in panels:
            indices=[i for i,_ in panel]
            backup=[(m,snapshot(m),m.backend) for _,m in panel]
            rec={"sweep":sweep+1,"layers":indices,"status":"running"}
            records.append(rec)
            modules=[m for _,m in panel]
            anchors=[]
            for m in modules:
                m.set_backend("torch");m.float().requires_grad_(True).train()
                anchors.append({n:p.detach().float().clone() for n,p in m.named_parameters() if n.endswith(".basis")})
            opt=optimizer_for(modules,a,a.lr_start)
            params=[p for m in modules for p in m.parameters() if p.requires_grad]
            losses=[];first_lr=None
            try:
                for local_step in range(a.sync_steps):
                    lr=schedule(global_step,total,a.lr_start,a.lr_end)
                    if first_lr is None:first_lr=lr
                    apply_lr(opt,lr,a)
                    window=train[(global_step*17+13)%len(train)]
                    w=window.to(a.device)
                    x=w[:,:-1];y=w[:,1:][:,-a.keep:]
                    with torch.no_grad():
                        if teacher_targets is None:
                            t,th=final_hidden(teacher,x,a.keep)
                        else:
                            # Exact pinned teacher logits and final hidden state, precomputed
                            # on the same tokens; the dense teacher need not reside on CUDA.
                            t,th=teacher_targets(window)
                    opt.zero_grad(set_to_none=True)
                    s,sh=final_hidden(student,x,a.keep)
                    temp=a.temperature
                    kl=F.kl_div((s.float()/temp).log_softmax(-1),(t.float()/temp).log_softmax(-1),
                                log_target=True,reduction="sum")/y.numel()*temp**2
                    ce=F.cross_entropy(s.float().reshape(-1,s.shape[-1]),y.flatten())
                    align=(sh.float()-th.float()).square().mean()/th.float().square().mean().clamp_min(1e-8)
                    reg=sum(basis_penalty(m,b) for m,b in zip(modules,anchors))
                    loss=.75*kl+.15*ce+.10*align+a.basis_reg*reg
                    if not torch.isfinite(loss):raise FloatingPointError("nonfinite global synchronization")
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
                    opt.step();global_step+=1;losses.append(float(loss.detach()))
                    del s,sh,t,th,loss,kl,ce,align,reg
                    if local_step==0 or local_step+1==a.sync_steps:
                        print(f"Sync {global_step}/{total} layers={[i+1 for i in indices]} lr={lr:.2e} loss={losses[-1]:.5f} ETA={(total-global_step)*(time.monotonic()-started)/global_step:.0f}s",flush=True)
            finally:
                del opt,params,anchors
                for m,_,_ in backup:
                    m.zero_grad(set_to_none=True);freeze(m.to(a.torch_dtype))
            # Fused backend may no longer be valid after basis learning: retain
            # reference for now, then re-profile each converted layer after sync.
            metric=heldout(student,val,a.device,a.keep)
            audit=safe_audit(student,val,a)
            ok=gate(base,current,metric,a) and audit["passed"] and (not strict_improvement or metric["nll"]<=current["nll"]+a.sync_nll_slack)
            rec.update(status="passed" if ok else "rolled_back",metric=metric,cache=audit,
                       first_lr=first_lr,last_lr=lr,first_loss=losses[0],last_loss=losses[-1])
            if ok:current=metric
            else:
                for m,state,backend in backup:m.load_state_dict(state,strict=True);m.set_backend(backend)
            del backup
            write_json(a.output/"sync-progress.json",records)
            cleanup()
    return current


def save_patch(student,meta,path):
    entries=[{"layer":i,"k":m.k,"method":m.method,"backend":m.backend,"state":snapshot(m)} for i,m in converted(student)]
    needed=sum(v.numel()*v.element_size() for e in entries for v in e["state"].values())
    if shutil.disk_usage(path.parent).free<needed+64*1024**2:raise OSError("insufficient disk space")
    tmp=path.with_suffix(".tmp")
    try:
        torch.save({"format":"aslm-v15-patch-v1","teacher":meta,"entries":entries},tmp)
        tmp.replace(path)
    finally:
        if tmp.exists():tmp.unlink()


def load_patch(model,path,revision,*,enable_triton=False):
    """Load exact trained compact tensors without recomputing covariance/eigenspaces."""
    from .v15_ops import AdaptiveFFN, CompactProjection
    from torch import nn
    patch=torch.load(path,map_location="cpu",weights_only=True)
    if patch["format"]!="aslm-v15-patch-v1" or patch["teacher"]["revision"]!=revision:
        raise ValueError("V15 patch or teacher revision mismatch")
    for e in patch["entries"]:
        layer=backbone(model).layers[e["layer"]];old=layer.mlp
        m=AdaptiveFFN.__new__(AdaptiveFFN);nn.Module.__init__(m)
        m.k,m.method,m.act_fn,m.intermediate_size=e["k"],e["method"],old.act_fn,old.gate_proj.out_features
        for attr in ("gate_up","down"):
            p=CompactProjection.__new__(CompactProjection);nn.Module.__init__(p)
            b=e["state"][attr+".basis"];w=e["state"][attr+".weight"];bias=e["state"].get(attr+".bias")
            p.blocks,p.k,p.in_features,p.out_features=b.shape[0],b.shape[-1],b.shape[0]*8,w.shape[0]
            p.backend=e["backend"] if enable_triton else "torch"
            p.basis=nn.Parameter(b);p.weight=nn.Parameter(w);p.bias=nn.Parameter(bias) if bias is not None else None
            setattr(m,attr,p)
        layer.mlp=freeze(m.to(device=old.gate_proj.weight.device,dtype=old.gate_proj.weight.dtype))
    return model


def smoke(teacher,student,tok,a):
    words=["Machine learning models learn useful representations from data and predict the next token in a sequence.",
           "The mathematical analysis explains how compression can reduce computational complexity without discarding essential information."]
    ws=[torch.tensor([tok.encode(w*6,add_special_tokens=False)[:33]]) for w in words]
    report={"teacher_cache":safe_audit(teacher,ws,a),"attempts":[]}
    if not report["teacher_cache"]["passed"]:raise RuntimeError("teacher cache audit failed")
    i=0;layer=backbone(student).layers[i];old=layer.mlp
    x,_=capture_input(teacher,i,ws[0],a.device)
    with torch.no_grad():
        z=old.act_fn(old.gate_proj(x))*old.up_proj(x);y=old(x)
        ci,cd=block_cov(x),block_cov(z)
        full=freeze(AdaptiveFFN(old,ci,cd,8))
        err=relative_rms(y,full(x));del full
    report["full_rank_relative_rms"]=err
    if not math.isfinite(err) or err>(.035 if a.torch_dtype==torch.bfloat16 else .003):
        raise RuntimeError(f"full-rank basis audit failed: {err}")
    x2,_=capture_input(teacher,i,ws[1],a.device)
    with torch.no_grad():y2=old(x2)
    train=[(x.cpu(),y.cpu(),y.cpu())];val=[(x2.cpu(),y2.cpu(),y2.cpu())]
    for k in (7,6,4):
        row={"k":k};report["attempts"].append(row)
        try:
            m=AdaptiveFFN(old,ci,cd,k)
            row["local"]=train_local(m,train,val,a,2)
            layer.mlp=m
            row["cache"]=safe_audit(student,ws,a)
            row["profile"]=profile(old,m,val,a)
            row["selected_cache"]=safe_audit(student,ws,a)
            if not row["selected_cache"]["passed"] and m.backend!="torch":
                m.set_backend("torch")
                row["profile"]["selected"]="torch"
                row["selected_cache"]=row["cache"]
            if row["cache"]["passed"] and row["selected_cache"]["passed"]:
                # Real backward through the rest of the 24-layer network. A
                # rejected update is allowed, but successful backward is mandatory.
                base=heldout(teacher,ws,a.device,a.keep);cur=heldout(student,ws,a.device,a.keep)
                import copy
                short=copy.copy(a);short.sync_steps=2;short.sync_sweeps=1;short.sync_layers=1
                row["sync"]=[]
                sync(teacher,student,ws,ws,base,cur,short,row["sync"])
                report["status"]="passed";write_json(a.output/"smoke.json",report)
                return report
        finally:
            layer.mlp=old;cleanup()
        write_json(a.output/"smoke.json",report)
    report["status"]="failed";write_json(a.output/"smoke.json",report)
    raise RuntimeError("no compressed native-precision FFN passed smoke cache audit")


def campaign(a):
    a.output=Path(a.output);a.output.mkdir(parents=True,exist_ok=True)
    if not torch.cuda.is_available():raise RuntimeError("V15 requires CUDA")
    a.torch_dtype=getattr(torch,a.dtype);set_precision()
    torch.manual_seed(a.seed);torch.set_num_threads(4)
    status={"version":"0.15.0","status":"running","stage":"load","layers":[],"sync":[],"stages":{}}
    def update(stage,state,**data):
        status["stage"]=stage;status["stages"][stage]={"status":state,**data}
        write_json(a.output/"status.json",status);print(stage,state,flush=True)
    try:
        teacher,student,tok,meta,_=load_pair(a.model,a.revision,a.torch_dtype,a.device)
        status["teacher"]=meta
        update("smoke","running");smoke(teacher,student,tok,a);update("smoke","passed")
        if a.smoke_only:
            status["status"]="passed";write_json(a.output/"status.json",status);return
        update("data","running")
        train=windows(tok,"train",a.train_windows,a.context,a.seed)
        if a.extra_windows:
            train+=extra_windows(tok,a.extra_windows,a.context,a.seed+9)
            random.Random(a.seed).shuffle(train)
        val=windows(tok,"validation",a.screen_windows,a.context,a.seed+1)
        test=windows(tok,"test",a.confirm_windows,a.context,a.seed+2)
        update("data","passed",train_windows=len(train),val_windows=len(val),test_windows=len(test))
        baseline=heldout(teacher,val,a.device,a.keep);current=baseline
        status["baseline_screen"]=baseline
        update("v14-isolated","running")
        legacy=prior_layer_profile(teacher,student,a.v14_patch,train,a,meta)
        write_json(a.output/"v14-isolated.json",legacy)
        update("v14-isolated",legacy["status"])
        # Coverage-first allocation: first install the least lossy genuinely
        # compressed rank everywhere possible. Only after global sync, revisit
        # rejected dense layers and then tighten existing ranks. This prevents
        # the earliest K4 layers from spending the full global quality budget.
        for passno in range(a.passes):
            layers=backbone(student).layers
            order=list(range(len(layers)))
            if passno and a.allocation=="coverage-first":
                order.sort(key=lambda i:isinstance(layers[i].mlp,AdaptiveFFN))
            for progress,i in enumerate(order,1):
                existing=layers[i].mlp
                if isinstance(existing,AdaptiveFFN):
                    if a.allocation!="coverage-first" or passno==0:continue
                    ranks=[k for k in a.ks if k<existing.k]
                elif a.allocation=="coverage-first":
                    ranks=[max(a.ks)]
                else:ranks=list(a.ks)
                if not ranks:continue
                rec={"layer":i,"pass":passno+1,"attempts":[],"status":"running",
                     "previous_k":existing.k if isinstance(existing,AdaptiveFFN) else None,"rank_candidates":ranks}
                status["layers"].append(rec)
                update(f"layer-{i+1:02d}-pass-{passno+1}","running")
                data=random.Random(a.seed+100*passno+i).sample(train,a.calibration_windows)
                current=replace_layer(teacher,student,i,data,val,baseline,current,a,rec,train,ranks)
                status["accepted_layers"]=len(converted(student))
                update(f"layer-{i+1:02d}-pass-{passno+1}",rec["status"],metric=current)
                print(f"Pass {passno+1}/{a.passes} progress: {progress}/24 | compressed={len(converted(student))} | screen PPL={current['perplexity']:.3f}",flush=True)
            update(f"sync-pass-{passno+1}","running")
            current=sync(teacher,student,train,val,baseline,current,a,status["sync"])
            update(f"sync-pass-{passno+1}","passed" if converted(student) else "no_replacements",metric=current)
        # Runtime qualification after all training. Re-profile on actual
        # input activations; check selected backend cache after *each* switch.
        update("runtime-profile","running")
        profiles=[]
        for i,m in converted(student):
            old=backbone(teacher).layers[i].mlp
            rows=[]
            for w in val[:3]:
                x,_=capture_input(student,i,w,a.device);rows.append((x.cpu(),))
            p=profile(old,m,rows,a)
            if m.backend!="torch":
                att=safe_audit(student,val,a)
                if not att["passed"]:
                    m.set_backend("torch");p["selected"]="torch";p["fused_model_fallback"]=True
                    p["selected_decode_speedup"]=p["dense"]["decode_ms"]/p["compact"]["decode_ms"]
            profiles.append({"layer":i,"k":m.k,**p})
        write_json(a.output/"operator-profiles.json",profiles)
        audit=safe_audit(student,val,a)
        if not audit["passed"]:raise RuntimeError("post-training cache audit failed")
        update("runtime-profile","passed",profiles=len(profiles))
        update("save","running")
        save_patch(student,meta,a.output/"candidate-patch.pt")
        update("save","passed",bytes=(a.output/"candidate-patch.pt").stat().st_size)
        update("independent-lm-speed","running")
        tr=heldout(teacher,test,a.device,a.keep);st=heldout(student,test,a.device,a.keep)
        ts=speed(teacher,test,a);ss=speed(student,test,a)
        parity=safe_audit(student,test,a);ratio=ss["tokens_per_second"]/ts["tokens_per_second"]
        summary={"teacher_parameters":count_params(teacher),"candidate_parameters":count_params(student),
                 "compressed_layers":len(converted(student)),
                 "layers":[{"layer":i,"k":m.k,"basis":m.method,"backend":m.backend} for i,m in converted(student)],
                 "teacher_lm":tr,"candidate_lm":st,"teacher_speed":ts,"candidate_speed":ss,"speedup":ratio,
                 "candidate_cache":parity,"quality_preserving_speed_claim":False,"two_x_achieved":False,"quality":{}}
        write_json(a.output/"summary.json",summary)
        update("independent-lm-speed","passed",speedup=ratio)
        # Neither benchmark is used to choose the candidate. Fast500 excludes
        # the Fast50 sample IDs; small datasets may furnish fewer than 500.
        first=None
        for limit in (50,500):
            stage=f"fast{limit}"
            update(stage,"running")
            manifest=a.output/f"{stage}-manifest.json"
            try:
                m=make_manifest(list(CORE),limit,a.seed+1000+limit,str(manifest),first,
                                allow_partial_limit=(limit==500))
                validate_manifest(m)
                if limit==50:first=str(manifest)
                ref=quality(teacher,tok,meta,manifest,a,f"teacher-{stage}.json")
                cand=quality(student,tok,{**meta,"parameters":count_params(student)},manifest,a,f"candidate-{stage}.json")
                comp=compare_quality(ref,cand,a.quality_tolerance)
                comp["disjoint_from_fast50"]=limit==500 and first is not None
                summary["quality"][stage]=comp
                update(stage,"passed" if comp["passed"] else "rejected")
            except Exception as exc:
                summary["quality"][stage]={"passed":False,"error":repr(exc)}
                update(stage,"failed",error=repr(exc))
            write_json(a.output/"summary.json",summary)
        eligible=(bool(converted(student)) and parity["passed"] and relative_gate(tr,st,a.max_ppl_ratio)
                  and ts["repeat_stable"] and ss["repeat_stable"]
                  and all(summary["quality"].get(f"fast{n}",{}).get("passed",False) for n in (50,500))
                  and summary["quality"].get("fast500",{}).get("disjoint_from_fast50",False) and ratio>1.)
        summary["quality_preserving_speed_claim"]=eligible
        summary["two_x_achieved"]=eligible and ratio>=2.
        write_json(a.output/"summary.json",summary)
        status["status"]="completed" if eligible else "completed_not_qualified"
        write_json(a.output/"status.json",status)
    except BaseException as exc:
        status["status"]="failed";status["error"]=repr(exc)
        if status["stage"] in status["stages"]:status["stages"][status["stage"]]["status"]="failed"
        write_json(a.output/"status.json",status);raise


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",default="Qwen/Qwen3.5-2B");p.add_argument("--revision",default="main")
    p.add_argument("--device",default="cuda:0");p.add_argument("--dtype",choices=["bfloat16","float32"],default="bfloat16")
    p.add_argument("--output",required=True);p.add_argument("--smoke-only",action="store_true");p.add_argument("--v14-patch")
    p.add_argument("--seed",type=int,default=42);p.add_argument("--context",type=int,default=128);p.add_argument("--keep",type=int,default=16)
    p.add_argument("--ks",type=int,nargs="+",default=[4,6,7],choices=[4,6,7])
    p.add_argument("--methods",nargs="+",default=["learned"],choices=["learned","dct"])
    p.add_argument("--train-windows",type=int,default=512);p.add_argument("--extra-windows",type=int,default=0)
    p.add_argument("--calibration-windows",type=int,default=64);p.add_argument("--local-holdout",type=int,default=8)
    p.add_argument("--screen-windows",type=int,default=24);p.add_argument("--confirm-windows",type=int,default=64)
    p.add_argument("--local-steps",type=int,default=120);p.add_argument("--passes",type=int,default=2)
    p.add_argument("--allocation",choices=["coverage-first","greedy"],default="coverage-first")
    p.add_argument("--recovery-steps",type=int,default=16);p.add_argument("--sync-steps",type=int,default=12);p.add_argument("--sync-layers",type=int,default=1);p.add_argument("--sync-sweeps",type=int,default=2)
    p.add_argument("--lr-start",type=float,default=1e-3);p.add_argument("--lr-end",type=float,default=5e-5)
    p.add_argument("--basis-lr-scale",type=float,default=.1);p.add_argument("--basis-reg",type=float,default=.001)
    p.add_argument("--align-weight",type=float,default=.15);p.add_argument("--temperature",type=float,default=2.)
    p.add_argument("--max-ppl-ratio",type=float,default=1.05);p.add_argument("--incremental-ppl-ratio",type=float,default=1.02)
    p.add_argument("--sync-nll-slack",type=float,default=.002);p.add_argument("--quality-tolerance",type=float,default=.04)
    p.add_argument("--no-triton",action="store_true");p.add_argument("--fused-rms",type=float,default=.025)
    p.add_argument("--op-repeats",type=int,default=30);p.add_argument("--tokens",type=int,default=128)
    p.add_argument("--prompts",type=int,default=5);p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--max-context",type=int,default=2048);p.add_argument("--max-gen",type=int,default=256)
    a=p.parse_args()
    if (not a.device.startswith("cuda") or a.context<16 or not 1<=a.keep<=a.context
        or not 1<=a.local_holdout<a.calibration_windows<=a.train_windows+a.extra_windows
        or min(a.local_steps,a.sync_steps)<2 or min(a.screen_windows,a.confirm_windows)<2
        or min(a.train_windows,a.passes,a.sync_layers,a.sync_sweeps,a.op_repeats,a.repeats,a.tokens,a.prompts,a.max_gen)<1
        or a.recovery_steps==1 or a.recovery_steps<0 or a.extra_windows<0 or a.prompts>a.confirm_windows or a.max_context<=a.max_gen
        or a.ks!=sorted(set(a.ks)) or len(set(a.methods))!=len(a.methods)
        or not 0<a.lr_end<=a.lr_start or not 0<a.basis_lr_scale<=1 or a.basis_reg<0
        or not 0<=a.align_weight<=1 or a.temperature<=0 or min(a.max_ppl_ratio,a.incremental_ppl_ratio)<1
        or not 0<=a.quality_tolerance<=1 or not 0<a.fused_rms<=.025 or a.sync_nll_slack<0):
        p.error("invalid V15 settings")
    campaign(a)


if __name__=="__main__":main()
