"""9B teacher → 1.787B native global spectral student. CUDA, optional FSDP2."""
import argparse
from dataclasses import asdict
import gc
import json
import math
import os
from pathlib import Path
import random
import time
from types import SimpleNamespace
import torch
import torch.distributed as dist
from torch.distributed.elastic.multiprocessing.errors import record
from .v19_config import TEACHER,REVISION,TEACHER_PARAMETERS,TEACHER_LAYERS,TRANSFORMERS,BUDGET,make_spec
from .v18_config import GlobalSpectralSpec,spectral_counts
from .v18_model import GlobalSpectralLM
from .v17_model import relations,tap_indices
from .v17_kd import teacher_groups,losses
from .v17_campaign import embedding_init,STAGES,file_sha256
from .v14_campaign import corpus,heldout,cache_audit,speed,quality,compare_quality
from .v14_ops import backbone
from .v13_protocol import CORE,write_json
from .v13_tasks import make_manifest,validate_manifest
from .v16_colab import window_key,text_samples
from .v16_campaign import atomic_save
from .v12_train import setup,barrier
from .v192_optim import CHOICES, make_optimizer, memory_snapshot
from .v193_precision import PRECISIONS, probe


def read(path):return json.loads(Path(path).read_text())


def compute_dtype(a):return getattr(a,"compute_dtype",torch.bfloat16)


def dispatch_teacher(m,device,dtype):
    from accelerate import infer_auto_device_map, dispatch_model
    free,total=torch.cuda.mem_get_info(device)
    budget=min(int(total*.72),int(free-2*2**30))
    if budget<=0:raise RuntimeError("Not enough free GPU memory for teacher offload")
    placement=infer_auto_device_map(m,max_memory={device.index:budget,"cpu":"38GiB"},
        no_split_module_classes=getattr(m,"_no_split_modules",None),dtype=dtype)
    if "disk" in placement.values():raise RuntimeError("Teacher CPU/GPU placement exceeded host RAM; no disk offload")
    print("Teacher placement: hybrid GPU/CPU (not eligible for resident-GPU speed comparisons)",flush=True)
    return dispatch_model(m,device_map=placement,main_device=device)


def teacher(device,a=None,*,defer_dispatch=False):
    import transformers
    from transformers import AutoModelForCausalLM,AutoTokenizer
    if transformers.__version__!=TRANSFORMERS:raise RuntimeError("pinned Transformers version required: "+TRANSFORMERS)
    tok=AutoTokenizer.from_pretrained(TEACHER,revision=REVISION,trust_remote_code=False)
    m=AutoModelForCausalLM.from_pretrained(TEACHER,revision=REVISION,dtype=compute_dtype(a),
        device_map={"":"cpu" if getattr(a,"teacher_offload",False) else str(device)},trust_remote_code=False).eval().requires_grad_(False)
    if sum(p.numel() for p in m.parameters())!=TEACHER_PARAMETERS or len(backbone(m).layers)!=TEACHER_LAYERS:
        raise RuntimeError("pinned text-only teacher architecture mismatch")
    if getattr(m.config,"_commit_hash",None) not in (None,REVISION):raise RuntimeError("teacher revision mismatch")
    if getattr(a,"teacher_offload",False) and not defer_dispatch:m=dispatch_teacher(m,device,compute_dtype(a))
    return m,tok


def fineweb(tok,count,context,seed):
    from datasets import load_dataset
    data=load_dataset("HuggingFaceFW/fineweb-edu","sample-10BT",split="train",streaming=True).shuffle(seed=seed,buffer_size=2048)
    rows=[];buf=[];seen=set()
    for doc in data:
        buf.extend(tok.encode(doc["text"]+"\n",add_special_tokens=False))
        while len(buf)>=context+1:
            win=buf[:context+1];del buf[:context+1]
            key=tuple(win)
            if key in seen:continue
            seen.add(key);rows.append(torch.tensor([win],dtype=torch.long))
            if len(rows)%512==0:print(f"FineWeb windows {len(rows)}/{count}",flush=True)
            if len(rows)==count:return rows
    raise RuntimeError("insufficient FineWeb windows")


def architecture(a):
    return getattr(a,"architecture","v19")


def config_for(a,vocab):
    factory=make_spec
    if architecture(a)=="v191":
        from .v191_model import make_spec as factory
    return factory(vocab,global_rank=a.global_rank,rope=not a.no_rope,learned_support=not a.fixed_support)


def model_for(a,c):
    if architecture(a)=="v191":
        from .v191_model import AllSpectralLM
        return AllSpectralLM(c)
    return GlobalSpectralLM(c)


def counts_for(a,c):
    if architecture(a)=="v191":
        from .v191_model import counts
        return counts(c)
    return spectral_counts(c)


def identity(a):
    return {**{k:getattr(a,k) for k in ("context","keep","topk","temperature","seed","train_windows",
            "validation_windows","test_windows","train_corpus","global_rank","no_rope","fixed_support")},
            "precision":getattr(a,"precision_name","bfloat16")}


@torch.no_grad()
def prepare(a,rank,world,device):
    out=a.output
    if rank==0:
        if (out/"targets.json").exists():raise FileExistsError("completed teacher cache already exists")
        out.mkdir(parents=True,exist_ok=True);(out/"targets").mkdir(exist_ok=True)
    barrier(world)
    m,tok=teacher(device,a,defer_dispatch=True)
    vocab=m.get_output_embeddings().weight.shape[0];c=config_for(a,vocab)
    if m.get_input_embeddings().weight.shape[0]!=vocab or len(tok)>vocab or a.topk>=vocab:raise ValueError("teacher vocabulary mismatch")
    if rank==0:
        print(f"Native student {counts_for(a,c)['trainable_parameters']:,} parameters; teacher cache ranks={world}",flush=True)
        train=(fineweb(tok,a.train_windows,a.context,a.seed) if a.train_corpus=="fineweb-edu"
               else corpus(tok,"train",a.train_windows,a.context,a.seed))
        windows={"train":train,"validation":corpus(tok,"validation",a.validation_windows,a.context,a.seed+1),
                 "test":corpus(tok,"test",a.test_windows,a.context,a.seed+2)}
        hashes={k:[window_key(w) for w in rows] for k,rows in windows.items()}
        for x,y in (("train","validation"),("train","test"),("validation","test")):
            if set(hashes[x])&set(hashes[y]):raise ValueError("exact window overlap between splits")
        atomic_save(windows,out/"windows.pt")
        initialization={}
        if architecture(a)=="v191":
            from .v191_init import initialize
            initialization=initialize(m,c,out,a.seed,compute_device=device)
        else:
            atomic_save(embedding_init(m,c.embedding_rank,a.seed),out/"embedding-init.pt")
        write_json(out/"preparation.json",{"teacher":TEACHER,"revision":REVISION,"teacher_parameters":TEACHER_PARAMETERS,
            "teacher_vocab":vocab,"config":asdict(c),"counts":counts_for(a,c),"architecture":architecture(a),
            "initialization":initialization,"settings":identity(a),"windows":hashes})
    barrier(world)
    if getattr(a,"teacher_offload",False):
        gc.collect();torch.cuda.empty_cache();m=dispatch_teacher(m,device,compute_dtype(a))
    windows=torch.load(out/"windows.pt",weights_only=True,map_location="cpu")
    meta=read(out/"preparation.json");captures={}
    taps=tap_indices(TEACHER_LAYERS)
    def hook(i):
        def capture(_,__,h):
            if isinstance(h,tuple):h=h[0]
            captures[i]=relations(h[:,-a.keep:]).detach().cpu()
        return capture
    handles=[backbone(m).layers[i].register_forward_hook(hook(i)) for i in taps]
    start=time.monotonic();indices=range(rank,len(windows["train"]),world)
    try:
        for j,i in enumerate(indices,1):
            w=windows["train"][i];captures.clear()
            z=m(input_ids=w[:,:-1].to(device),use_cache=False,logits_to_keep=a.keep).logits
            if z.shape!=(1,a.keep,vocab):raise ValueError("teacher logits shape mismatch")
            ids,logp=teacher_groups(z,a.topk,a.temperature)
            rel=torch.stack([captures[t] for t in taps],dim=1)
            if not torch.isfinite(logp).all() or not torch.isfinite(rel).all():raise FloatingPointError("nonfinite teacher targets")
            atomic_save({"window":meta["windows"]["train"][i],"ids":ids.cpu(),"logp":logp.cpu(),
                         "relations":rel.to(torch.bfloat16).cpu()},out/"targets"/f"{i:07d}.pt")
            if j%16==0 or j==len(indices):
                print(f"Teacher rank {rank}: {j}/{len(indices)} | ETA {(len(indices)-j)*(time.monotonic()-start)/j:.0f}s",flush=True)
    finally:
        for h in handles:h.remove()
    barrier(world)
    if rank==0:
        if sum(1 for _ in (out/"targets").glob("*.pt"))!=len(windows["train"]):raise RuntimeError("teacher cache incomplete")
        write_json(out/"targets.json",{**meta,"status":"completed","relation_dtype":"bfloat16","logp_dtype":"float32"})
    del m,tok,windows;gc.collect();torch.cuda.empty_cache()


def load_data(a):
    source=a.teacher_cache or a.output
    meta=read(source/"targets.json")
    if meta.get("architecture","v19")!=architecture(a):raise ValueError("teacher initialization architecture mismatch")
    if meta["revision"]!=REVISION or meta["teacher"]!=TEACHER or meta["teacher_parameters"]!=TEACHER_PARAMETERS:
        raise ValueError("teacher cache identity mismatch")
    # Routing variants can reuse the same teacher targets; other preparation settings must match.
    for k,v in identity(a).items():
        if k not in ("global_rank","no_rope","fixed_support") and meta["settings"].get(k,"bfloat16" if k=="precision" else None)!=v:raise ValueError("cache mismatch: "+k)
    windows=torch.load(source/"windows.pt",weights_only=True,map_location="cpu")
    for name,rows in windows.items():
        if [window_key(w) for w in rows]!=meta["windows"][name]:raise ValueError("data fingerprint mismatch")
    c=config_for(a,meta["teacher_vocab"])
    if c.embedding_rank!=meta["config"]["embedding_rank"]:raise ValueError("embedding cache mismatch")
    return source,meta,windows,c


def stage_steps(steps):
    first=max(1,int(.2*steps));middle=max(1,int(.6*steps))
    return (first,middle,max(1,steps-first-middle))


def save_student(m,c,rank,world,out,step,val,name,arch="v19",dtype=torch.bfloat16):
    if world>1:
        from torch.distributed.checkpoint.state_dict import get_model_state_dict,StateDictOptions
        state=get_model_state_dict(m,options=StateDictOptions(full_state_dict=True,cpu_offload=True))
    else:state=m.state_dict()
    if rank==0:
        # Portable weights only. Preserve routing scores and non-weight buffers;
        # this is not an exact optimizer-resume checkpoint.
        compact={k:(v.detach().to(device="cpu",dtype=dtype) if v.is_floating_point() and
                    ("weight" in k) else v.detach().cpu()) for k,v in state.items()}
        atomic_save({"architecture":arch,"config":asdict(c),"state":compact,"teacher":TEACHER,
            "revision":REVISION,"selected_step":step,"selected_stage":name,"validation":val,
            "checkpoint_precision":f"{dtype} weights; FP32 routing scores"},out/"student.pt")
        print(f"Selected {name} checkpoint at step {step}, PPL {val['perplexity']:.3f}",flush=True)
    del state
    barrier(world)


def train(a,rank,world,device,*,tiny=False):
    source,meta,windows,c=load_data(a);out=a.output
    if rank==0:
        out.mkdir(parents=True,exist_ok=True)
        if (out/"student.pt").exists():raise FileExistsError("student already exists; choose new output")
    barrier(world)
    torch.manual_seed(a.seed);random.seed(a.seed)
    m=model_for(a,c);n=sum(p.numel() for p in m.parameters())
    if n!=counts_for(a,c)["trainable_parameters"] or n>BUDGET:raise AssertionError("parameter budget mismatch")
    if architecture(a)=="v191":
        from .v191_init import restore
        restore(m,source)
        if rank==0:write_json(out/"architecture.json",m.architecture_report())
    else:
        m.embed.weight.data.copy_(torch.load(source/"embedding-init.pt",weights_only=True,map_location="cpu"))
    m.activation_checkpointing=True
    if world>1:
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.fsdp import fully_shard,MixedPrecisionPolicy
        mesh=init_device_mesh("cuda",(world,))
        # Keep gathered master parameters FP32; autocast large matmuls to BF16.
        # This avoids rounding the learned frequency-score ordering in FSDP.
        policy=MixedPrecisionPolicy(param_dtype=None,reduce_dtype=torch.float32)
        for block in m.blocks:fully_shard(block,mesh=mesh,mp_policy=policy)
        fully_shard(m,mesh=mesh,mp_policy=policy)
    else:m.to(device)
    opt,optimizer_info=make_optimizer(m.parameters(),getattr(a,"optimizer","auto"),STAGES[0][3],device,world,n)
    cache_casts=optimizer_info["autocast_weight_cache"]
    dtype=compute_dtype(a);scale=128. if dtype==torch.float16 else 1.
    cpu_grad=optimizer_info["resolved"]=="cpu-grad-offload"
    if rank==0:
        print("Optimizer:",json.dumps(optimizer_info),flush=True)
        print("GPU memory before training:",memory_snapshot(device),flush=True)
    perstep=world*a.accumulation*a.context;planned=max(3,math.ceil(a.tokens/perstep))
    if a.smoke:planned=3
    report={"status":"running","teacher":TEACHER,"revision":REVISION,"config":asdict(c),"counts":counts_for(a,c),"architecture":architecture(a),
        "world_size":world,"tokens_per_step":perstep,"requested_tokens":a.tokens,"planned_steps":planned,
        "optimizer":optimizer_info,"memory_before_training":memory_snapshot(device),
        "distinct_training_input_tokens":len(windows["train"])*a.context,"steps":0,"input_token_exposures":0,
        "supervised_tokens":0,"stages":[],"settings":identity(a),"checkpoint_note":f"portable {dtype} weights only","loss_scale":scale,"overflow_retries":0}
    if rank==0:write_json(out/"training.json",report)
    order=list(range(len(windows["train"])));rng=random.Random(a.seed);rng.shuffle(order)
    start=time.monotonic();best=math.inf;cursor=0
    def validate():
        with torch.autocast(device_type=device.type,dtype=dtype,enabled=device.type=="cuda",cache_enabled=cache_casts):
            val=heldout(m,windows["validation"],device,a.keep)
        m.train()
        return val
    report["initial_validation"]=validate()
    for stage_index,((name,fraction,weights,lr0,lr1),limit) in enumerate(zip(STAGES,stage_steps(planned))):
        m.set_training_stage(stage_index);m.train()
        stamp=time.monotonic();done=0
        consecutive_overflows=0
        while done<limit:
            step=done
            stop=step>0 and a.max_train_minutes>0 and time.monotonic()-stamp>=a.max_train_minutes*60*fraction
            if world>1:
                flag=torch.tensor(int(stop if rank==0 else False),device=device);dist.broadcast(flag,src=0);stop=bool(flag.item())
            if stop:break
            progress=step/max(1,limit-1)
            if architecture(a)=="v191":
                m.set_training_progress(stage_index,progress)
            lr=lr0*(lr1/lr0)**progress
            for g in opt.param_groups:g["lr"]=lr
            opt.zero_grad(set_to_none=True);total_loss=0.
            retry_order=order.copy() if dtype==torch.float16 else None
            retry_rng=rng.getstate() if dtype==torch.float16 else None
            for j in range(a.accumulation):
                # Every rank uses a different deterministic window; no rank
                # diverges in number of FSDP collectives.
                base=(cursor+j)*world
                if base and base//len(order)!=(base-world)//len(order):rng.shuffle(order)
                i=order[(base+rank)%len(order)]
                w=windows["train"][i].to(device)
                row=torch.load(source/"targets"/f"{i:07d}.pt",weights_only=True,map_location="cpu")
                if row["window"]!=meta["windows"]["train"][i]:raise ValueError("cached target mismatch")
                with torch.autocast(device_type=device.type,dtype=dtype,enabled=device.type=="cuda",cache_enabled=cache_casts):
                    result,features=m(w[:,:-1],logits_to_keep=a.keep,return_relations=True)
                loss,_=losses(result.logits,w[:,1:][:,-a.keep:],features,row["ids"].to(device),
                    row["logp"].to(device),row["relations"].to(device),a.temperature,weights)
                if not torch.isfinite(loss):raise FloatingPointError("nonfinite distillation loss")
                (loss*scale/a.accumulation).backward();total_loss+=float(loss.detach())/a.accumulation
            if cpu_grad:
                norm=opt.unscale_and_clip(scale)
            else:
                if scale!=1.:
                    for param in m.parameters():
                        if param.grad is not None:param.grad.div_(scale)
                norm=float(torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=False,foreach=False))
            if not math.isfinite(norm):
                if dtype!=torch.float16 or scale<=1. or consecutive_overflows>=8:
                    raise FloatingPointError("nonfinite gradients after loss unscaling")
                scale=max(1.,scale/2);consecutive_overflows+=1;report["overflow_retries"]+=1
                report["loss_scale"]=scale;opt.zero_grad(set_to_none=True)
                order[:]=retry_order;rng.setstate(retry_rng)
                print(f"FP16 gradient overflow; retry update at loss scale {scale}",flush=True)
                continue
            consecutive_overflows=0
            cursor+=a.accumulation
            if stage_index==0 and step==0 and device.type=="cuda" and optimizer_info["resolved"]!="adamw":
                # Release idle allocator blocks before moments are first materialized.
                torch.cuda.empty_cache()
            opt.step();done+=1;report["steps"]+=1
            report["input_token_exposures"]+=perstep;report["supervised_tokens"]+=world*a.accumulation*a.keep
            if done==1 or done%a.log_every==0 or done==limit:
                elapsed=time.monotonic()-stamp;rate=done*perstep/max(elapsed,1e-6)
                average=torch.tensor(total_loss,device=device)
                if world>1:dist.all_reduce(average);average/=world
                if rank==0:
                    eta=(limit-done)*perstep/rate
                    if a.max_train_minutes:eta=min(eta,max(0,a.max_train_minutes*60*fraction-elapsed))
                    mem=memory_snapshot(device);report["memory"]=mem
                    report["last"]={"stage":name,"steps":done,"loss":float(average),"lr":lr,"tokens_per_second":rate,"eta_seconds":eta}
                    memory_text=(f" | GPU peak {mem['peak_reserved_bytes']/2**30:.2f} GiB reserved" if mem else "")
                    print(f"{name} {done}/{limit} | {report['input_token_exposures']:,} tokens | loss={float(average):.4f} | {rate:.1f} tok/s | ETA {eta:.0f}s{memory_text}",flush=True)
                    write_json(out/"training.json",report)
        opt.zero_grad(set_to_none=True);val=validate()
        report["stages"].append({"name":name,"steps":done,"planned":limit,"validation":val,"seconds":time.monotonic()-stamp})
        improved=val["nll"]<best
        if world>1:
            flag=torch.tensor(int(improved if rank==0 else False),device=device);dist.broadcast(flag,src=0);improved=bool(flag.item())
        if improved:
            best=val["nll"];report["selected_step"]=report["steps"];report["selected_stage"]=name
            report["selected_input_token_exposures"]=report["input_token_exposures"]
            save_student(m,c,rank,world,out,report["steps"],val,name,architecture(a),dtype)
        if rank==0:write_json(out/"training.json",report)
    report["status"]="completed" if report["steps"]>=planned else "time_limited"
    report["elapsed_seconds"]=time.monotonic()-start
    report["memory"]=memory_snapshot(device)
    if rank==0:write_json(out/"training.json",report)
    del m,opt;gc.collect()


def evaluate(a,device):
    source,meta,windows,c=load_data(a);out=a.output
    ckpt=out/"student.pt";manifest=out/"fast50-manifest.json"
    if a.fast50:
        if not manifest.exists():make_manifest(list(CORE),50,a.seed+31,str(manifest))
        validate_manifest(read(manifest))
    dtype=compute_dtype(a)
    precision=getattr(a,"precision_name","bfloat16")
    setup=SimpleNamespace(device=str(device),dtype=precision,prompts=a.prompts,tokens=a.decode_tokens,
        repeats=a.repeats,max_context=a.max_context,max_gen=a.max_gen,output=out)
    report={"status":"running","teacher":TEACHER,"revision":REVISION,"counts":counts_for(a,c),"architecture":architecture(a),
        "parameter_reduction":1-counts_for(a,c)["trainable_parameters"]/TEACHER_PARAMETERS,
        "gpu":torch.cuda.get_device_name(device),"protocol":("CPU/GPU teacher offload, raw zero-shot Fast50" if getattr(a,"teacher_offload",False) else "same single-resident GPU, raw zero-shot Fast50"),
        "precision":precision,"teacher_placement":"cpu-gpu-offload" if getattr(a,"teacher_offload",False) else "gpu-resident","models":{}}
    def one(m,tok,role,identity):
        m.eval()
        precision_audit=None
        if role=="student" and architecture(a)=="v191":
            from .v191_audit import dual_audit
            precision_audit=dual_audit(m,windows["test"],device,dtype)
            audit=dict(precision_audit["precisions"][precision])
            audit["passed"]=precision_audit["passed"]
            write_json(out/"precision-audit.json",precision_audit)
        else:
            audit=cache_audit(m,windows["test"],device,dtype)
        metrics={"lm":heldout(m,windows["test"],device,a.keep),"cache_audit":audit,
            "parameters":sum(p.numel() for p in m.parameters())}
        if precision_audit is not None:metrics["precision_audit"]=precision_audit
        if audit["passed"]:
            metrics["gpu"]=speed(m,windows["test"],setup)
            metrics["gpu"]["memory_note"]=("CPU/GPU offloaded teacher; not a resident GPU speed baseline" if role=="teacher" and getattr(a,"teacher_offload",False) else "single resident model; absolute peak includes model and runtime")
            metrics["text"]=text_samples(m,tok,{"text_tokens":a.decode_tokens},setup)
            if role=="student":
                with torch.no_grad():
                    state=m(windows["test"][0][:,:-1].to(device),use_cache=True,logits_to_keep=1).past_key_values
                    metrics["routing"]=m.routing_report(state)
            if a.fast50:
                try:quality(m,tok,identity,manifest,setup,f"{role}-fast50.json")
                except Exception as exc:metrics["fast50_error"]=repr(exc)
        report["models"][role]=metrics;write_json(out/"results.json",report)
    t,tok=teacher(device,a);one(t,tok,"teacher",{"model":TEACHER,"revision":REVISION,"native":False,"parameters":TEACHER_PARAMETERS})
    del t;gc.collect();torch.cuda.empty_cache()
    payload=torch.load(ckpt,map_location="cpu",weights_only=True)
    if payload["revision"]!=REVISION or payload["config"]!=asdict(c):raise ValueError("checkpoint identity mismatch")
    if payload.get("architecture","v19")!=architecture(a):raise ValueError("student architecture mismatch")
    m=model_for(a,c);m.load_state_dict(payload["state"],strict=True);del payload
    m=m.to(device=device,dtype=torch.float32 if architecture(a)=="v191" else dtype).eval()
    one(m,tok,"student",{"model":"ASLM-1.785B-v191" if architecture(a)=="v191" else "ASLM-1.787B-v19",
        "revision":REVISION,"native":True,"checkpoint_id":file_sha256(ckpt),"parameters":counts_for(a,c)["trainable_parameters"]})
    r,s=report["models"]["teacher"],report["models"]["student"]
    report["perplexity_ratio"]=s["lm"]["perplexity"]/r["lm"]["perplexity"]
    report["speedup"]=s["gpu"]["tokens_per_second"]/r["gpu"]["tokens_per_second"] if "gpu" in r and "gpu" in s else None
    if getattr(a,"teacher_offload",False):
        report["offloaded_teacher_speed_ratio"]=report["speedup"];report["speedup"]=None
    if a.fast50 and all((out/f"{role}-fast50.json").exists() for role in ("teacher","student")):
        try:report["fast50"]=compare_quality(read(out/"teacher-fast50.json"),read(out/"student-fast50.json"),.04)
        except Exception as exc:report["fast50_error"]=repr(exc)
    report["quality_preserving_speed_claim_eligible"]=bool(report.get("fast50",{}).get("passed") and
        report["perplexity_ratio"]<=1.05 and report["speedup"] and report["speedup"]>1 and
        r["gpu"]["repeat_stable"] and s["gpu"]["repeat_stable"])
    report["status"]="completed" if r["cache_audit"]["passed"] and s["cache_audit"]["passed"] and (not a.fast50 or "fast50" in report) else "partial"
    write_json(out/"results.json",report)
    print("RESULT",report["status"],"PPL ratio",report["perplexity_ratio"],"speedup",report["speedup"],flush=True)
    if architecture(a)=="v191" and report["status"]!="completed":
        raise RuntimeError("V191 evaluation incomplete; inspect results.json and precision-audit.json")


@record
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase",choices=("prepare","train","evaluate"),required=True)
    p.add_argument("--architecture",choices=("v19","v191"),default="v19")
    p.add_argument("--precision",choices=PRECISIONS,default="auto",help="probe native BF16, otherwise FP16")
    p.add_argument("--optimizer",choices=CHOICES,default="auto",
                   help="auto: FP32 AdamW >=38 GiB, 8-bit >=18 GiB, CPU gradient and moment offload below 18 GiB")
    p.add_argument("--full-geometry-smoke",action="store_true",
                   help="three optimizer updates using the requested context/keep/topk/accumulation")
    p.add_argument("--output",type=Path,required=True);p.add_argument("--teacher-cache",type=Path)
    p.add_argument("--tokens",type=int,default=10_000_000);p.add_argument("--context",type=int,default=256)
    p.add_argument("--keep",type=int,default=64);p.add_argument("--topk",type=int,default=256)
    p.add_argument("--temperature",type=float,default=2.);p.add_argument("--seed",type=int,default=42)
    p.add_argument("--train-windows",type=int,default=8192);p.add_argument("--validation-windows",type=int,default=16)
    p.add_argument("--test-windows",type=int,default=50);p.add_argument("--train-corpus",choices=("fineweb-edu","wikitext103"),default="fineweb-edu")
    p.add_argument("--global-rank",type=int,choices=(32,48,64,80,96),default=64)
    p.add_argument("--no-rope",action="store_true");p.add_argument("--fixed-support",action="store_true")
    p.add_argument("--max-train-minutes",type=float,default=180);p.add_argument("--accumulation",type=int,default=1)
    p.add_argument("--threads",type=int,default=4);p.add_argument("--log-every",type=int,default=10)
    p.add_argument("--fast50",action=argparse.BooleanOptionalAction,default=True)
    p.add_argument("--prompts",type=int,default=5);p.add_argument("--decode-tokens",type=int,default=64)
    p.add_argument("--repeats",type=int,default=2);p.add_argument("--max-context",type=int,default=2048)
    p.add_argument("--max-gen",type=int,default=256);p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    if a.smoke:
        if not a.full_geometry_smoke:
            a.context=32;a.keep=8;a.topk=16;a.accumulation=1
        # The memory smoke retains full context and accumulation; all phases
        # construct identical small data caches and run three real updates.
        a.train_windows=8;a.validation_windows=2;a.test_windows=2;a.train_corpus="wikitext103"
        a.max_train_minutes=0;a.fast50=False;a.prompts=1;a.decode_tokens=8;a.repeats=1
    if not 1<=a.keep<=a.context or a.context<12 or min(a.tokens,a.train_windows,a.validation_windows,a.test_windows,
        a.topk,a.accumulation,a.threads,a.log_every,a.prompts,a.decode_tokens,a.repeats)<1 or a.temperature<=0 or a.max_train_minutes<0:
        p.error("invalid geometry or budget")
    if not torch.cuda.is_available():raise RuntimeError("CUDA GPU required")
    rank,world,device=setup("cuda",a.threads)
    if architecture(a)=="v191":
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32=False
    try:
        a.compute_dtype,hardware=probe(device,a.precision)
        a.precision_name=hardware["precision"];gib=hardware["gpu_capacity_gib"]
        a.teacher_offload=gib<21 or hardware["gpu_free_gib"]<20
        hardware["teacher_offload"]=a.teacher_offload
        print("GPU hardware:",json.dumps(hardware),flush=True)
        if rank==0:
            a.output.mkdir(parents=True,exist_ok=True);write_json(a.output/"hardware.json",hardware)
        if gib<12:raise RuntimeError("Full 1.785B architecture needs at least 12 GiB visible GPU RAM for this path")
        if world>1 and (a.compute_dtype==torch.float16 or a.teacher_offload):
            raise RuntimeError("Adaptive FP16 or hybrid teacher placement requires single-device execution")
        if a.teacher_offload and a.phase in ("prepare","evaluate"):
            import psutil
            if psutil.virtual_memory().available<26*2**30:
                raise RuntimeError("Hybrid 9B teacher placement requires at least 26 GiB available host RAM")
        if a.phase=="train" and world==1 and (a.optimizer=="cpu-grad-offload" or (a.optimizer=="auto" and gib<18)):
            import psutil
            if psutil.virtual_memory().available<24*2**30:
                raise RuntimeError("CPU gradient/moment offload requires at least 24 GiB available host RAM")
        if a.phase=="train" and world==1 and gib<38 and a.optimizer=="adamw":
            raise RuntimeError("Full FP32 AdamW arrays exceed this GPU budget; choose --optimizer auto, adamw8bit, or cpu-offload")
        if a.phase=="train" and world>1 and a.optimizer not in ("auto","adamw"):
            raise RuntimeError("Use sharded AdamW for distributed training")
        torch.cuda.reset_peak_memory_stats(device)
        print(f"GPU {torch.cuda.get_device_name(device)} | {gib:.2f} GiB | phase={a.phase}",flush=True)
        if a.phase=="evaluate" and world!=1:raise RuntimeError("evaluation must run on one GPU")
        if a.phase=="train" and a.train_windows<world:raise ValueError("training windows must cover all ranks")
        if a.phase=="prepare":
            if a.teacher_cache is not None:p.error("prepare cannot reuse --teacher-cache")
            prepare(a,rank,world,device)
        elif a.phase=="train":train(a,rank,world,device)
        else:evaluate(a,device)
    except torch.cuda.OutOfMemoryError as exc:
        # Never continue partially applied optimizer updates. A fresh process
        # may retry from the intact teacher cache and initialization files.
        if rank==0:
            a.output.mkdir(parents=True,exist_ok=True)
            write_json(a.output/"memory-failure.json",{"phase":a.phase,"optimizer_requested":a.optimizer,
                "memory":memory_snapshot(device),"error":str(exc)})
        raise
    finally:
        if world>1:dist.destroy_process_group()


if __name__=="__main__":main()
