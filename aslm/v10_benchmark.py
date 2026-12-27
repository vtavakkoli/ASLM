"""CPU/CUDA evaluation of the same frozen checkpoint and pretrained controls."""
import argparse
import gc
import hashlib
import platform
import json
import math
import resource
import statistics
import time
from pathlib import Path
import torch
from torch.nn import functional as F
from .v10 import (MODELS,Recipe10,recipe_for,model_from_config,convert10,freeze10,
                  set_tier10,storage10,layers10,count)
from .v10_data import packed_windows,digest
from .v10_controller import fit_controller,Controller
from .v08_data import prepare_tasks
from .v08_benchmark import score_task,task_summary
from .smol_benchmark import write_report,sync


def load_checkpoint(folder,device,dtype):
    from transformers import AutoConfig,AutoTokenizer,GenerationConfig
    folder=Path(folder)
    meta=json.loads((folder/"metadata.json").read_text())
    tok=AutoTokenizer.from_pretrained(folder,trust_remote_code=False)
    model=model_from_config(AutoConfig.from_pretrained(folder,trust_remote_code=False))
    model.generation_config=GenerationConfig.from_pretrained(folder)
    r=Recipe10(**meta["recipe"]) if meta["recipe"] else None
    if r:
        convert10(model,r)
    state=torch.load(folder/"weights.pt",map_location="cpu",weights_only=True)
    model.load_state_dict(state,strict=True)
    del state;gc.collect()
    # Select learned ranks in the original FP32 before casting.
    model=model.to(device)
    freeze10(model,dtype)
    model=model.to(dtype=dtype)
    return model.eval(),tok,meta


def load_pretrained(family,variant,k,device,dtype):
    from transformers import AutoModelForCausalLM,AutoTokenizer
    tok=AutoTokenizer.from_pretrained(MODELS[family],trust_remote_code=False)
    model=AutoModelForCausalLM.from_pretrained(MODELS[family],dtype=dtype,
        trust_remote_code=False,attn_implementation="sdpa").to(device).eval()
    expected="llama" if family=="smol" else "qwen3_5_text"
    if model.config.model_type!=expected:
        raise ValueError(f"unexpected text-only model: {model.config.model_type}")
    r=recipe_for(family,k,False,pretrained=True) if variant=="pretrained-spectral" else None
    original=count(model)
    if r:
        convert10(model,r,from_dense=True);freeze10(model,dtype);model.to(dtype=dtype)
    return model.eval(),tok,{"model":family,"variant":variant,"recipe":None if r is None else r.__dict__,
                "parameter_counts":{"original_dense_parameters":original},"actual_tokens":0,"protocol":{}}


def tasks_digest(items):
    h=hashlib.sha256()
    for name,cases in sorted(items.items()):
        h.update(name.encode())
        for category,p,choices,label in cases:
            h.update(json.dumps([category,p.cpu().tolist(),choices,label],separators=(",",":")).encode())
    return h.hexdigest()


def hardware(device):
    import transformers
    d={"torch":str(torch.__version__),"transformers":transformers.__version__,
       "architecture":platform.machine(),"cpu_capability":torch.backends.cpu.get_cpu_capability(),
       "torch_threads":torch.get_num_threads()}
    if torch.device(device).type=="cuda":
        props=torch.cuda.get_device_properties(device)
        d.update({"gpu_name":props.name,"gpu_compute_capability":[props.major,props.minor],
                  "gpu_total_bytes":props.total_memory,"cuda":torch.version.cuda})
    return d


def budget(model,prompt,controller):
    if not layers10(model):
        return 1.
    f=1. if controller is None else controller.choose(model,prompt)
    set_tier10(model,f)
    return f


@torch.inference_mode()
def evaluate(model,tok,items,heldout,a,controller=None):
    rows={}; selections=[];task_start=time.monotonic()
    for name,cases in items.items():
        rows[name]=[];phase_start=time.monotonic()
        for i,item in enumerate(cases,1):
            selections.append(budget(model,item[1],controller))
            rows[name].append(score_task(model,item))
            if i%10==0 or i==len(cases):
                print(f"{name} {i}/{len(cases)} accuracy={sum(x['correct'] for x in rows[name])/i:.2%} ETA={(time.monotonic()-phase_start)/i*(len(cases)-i):.0f}s",flush=True)
    # Score the second half only: controller observes the prefix, not future
    # targets. Full/dense runs use exactly the same scoring positions.
    loss=0.;correct=0;n=0;lm_choices=[];phase_start=time.monotonic()
    for i,ids in enumerate(heldout,1):
        ids=ids.to(a.device,dtype=torch.long)[None]
        p=ids.shape[1]//2
        lm_choices.append(budget(model,ids[:,:p],controller))
        log=model(input_ids=ids[:,:-1],use_cache=False).logits[:,p-1:].float()
        y=ids[:,p:]
        loss+=F.cross_entropy(log.reshape(-1,log.shape[-1]),y.flatten(),reduction="sum").item()
        correct+=int((log.argmax(-1)==y).sum());n+=y.numel()
        if i%10==0 or i==len(heldout):
            print(f"LM {i}/{len(heldout)} NLL={loss/n:.4f} ETA={(time.monotonic()-phase_start)/i*(len(heldout)-i):.0f}s",flush=True)
    sync(a.device)
    task_seconds=time.monotonic()-task_start
    prompts=[w[:min(a.prompt_tokens,len(w)-1)].to(a.device,dtype=torch.long)[None] for w in heldout[:a.prompts]]
    pad=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    def generate(prompt,nt):
        f=budget(model,prompt,controller)
        seq=model.generate(input_ids=prompt,attention_mask=torch.ones_like(prompt),do_sample=False,
                    min_new_tokens=nt,max_new_tokens=nt,use_cache=True,pad_token_id=pad)
        tail=seq[0,prompt.shape[1]:]
        if len(tail)!=nt:
            raise RuntimeError("fixed-length decode failed")
        return tail,f
    generate(prompts[0],min(2,a.tokens))
    sync(a.device)
    if str(a.device).startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(a.device)
    total=0.;stable=True;decode_choices=[];decode_ids=[];phase_start=time.monotonic()
    for i,prompt in enumerate(prompts,1):
        times=[];first=None
        for j in range(a.repeats):
            sync(a.device);start=time.perf_counter()
            ids,f=generate(prompt,a.tokens)
            sync(a.device);times.append(time.perf_counter()-start)
            ids=ids.tolist()
            if first is None:
                first=ids
                decode_choices.append(f)
            else:
                stable &= ids==first
        total+=statistics.median(times);decode_ids.append(first)
        print(f"Decode {i}/{len(prompts)} {i*a.tokens/total:.2f} tok/s ETA={(time.monotonic()-phase_start)/i*(len(prompts)-i):.0f}s",flush=True)
    cuda_peak=torch.cuda.max_memory_allocated(a.device) if str(a.device).startswith("cuda") else None
    result={"tasks":{k:task_summary(v) for k,v in rows.items()},
            "lm":{"nll":loss/n,"perplexity":math.exp(min(loss/n,80)),"accuracy":correct/n,"tokens":n},
            "tps":len(prompts)*a.tokens/total,"seconds":total,"generated_tokens":len(prompts)*a.tokens,
            "all_repeats_stable":stable,"decode_sha256":hashlib.sha256(json.dumps(decode_ids,separators=(",",":")).encode()).hexdigest(),
            "peak_cuda_decode_bytes":cuda_peak,
            "process_peak_rss_bytes":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
            "storage":storage10(model),"task_and_lm_seconds":task_seconds,
            "controller_tier_fraction":{"tasks":sum(selections)/max(1,len(selections)),
                                        "lm":sum(lm_choices)/len(lm_choices),
                                        "decode":sum(decode_choices)/len(decode_choices)}}
    # Return token IDs only internally for same-checkpoint ablation; not in JSON.
    return result,decode_ids


def main():
    p=argparse.ArgumentParser(description=__doc__)
    source=p.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint")
    source.add_argument("--model",choices=MODELS)
    p.add_argument("--variant",choices=("pretrained-dense","pretrained-spectral"),default="pretrained-dense")
    p.add_argument("--k",type=int,default=32)
    p.add_argument("--device",default="cuda:0")
    p.add_argument("--dtype",choices=("float32","bfloat16"),default="bfloat16")
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--corpus",choices=("wikitext103","synthetic"),default="wikitext103")
    p.add_argument("--suite",choices=("fast50","all"),default="all")
    p.add_argument("--limit",type=int,default=50)
    p.add_argument("--windows",type=int,default=50)
    p.add_argument("--context",type=int,default=128)
    p.add_argument("--prompts",type=int,default=5)
    p.add_argument("--prompt-tokens",type=int,default=64)
    p.add_argument("--tokens",type=int,default=64)
    p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--fold",type=int,default=1)
    p.add_argument("--eval-seed",type=int,default=2027)
    p.add_argument("--controller-file")
    p.add_argument("--fit-controller",action="store_true")
    p.add_argument("--calibration-windows",type=int,default=128)
    p.add_argument("--controller-delta",type=float,default=.1)
    p.add_argument("--output",required=True)
    a=p.parse_args()
    if min(a.threads,a.limit,a.windows,a.context-1,a.prompts,a.prompt_tokens,a.tokens,a.repeats)<1 or a.limit>50 or a.prompts>a.windows or a.fold<0:
        p.error("invalid evaluation sizes")
    if a.fit_controller and not a.controller_file:
        p.error("provide --controller-file")
    torch.set_num_threads(a.threads)
    torch.set_float32_matmul_precision("highest")
    dtype=getattr(torch,a.dtype)
    if a.checkpoint:
        model,tok,meta=load_checkpoint(a.checkpoint,a.device,dtype)
        if a.corpus!=meta["protocol"]["corpus"]:
            p.error("evaluation corpus must match checkpoint protocol")
    else:
        model,tok,meta=load_pretrained(a.model,a.variant,a.k,a.device,dtype)
    heldout=packed_windows(tok,a.corpus,"test",a.windows,a.context,a.eval_seed,skip=a.fold*a.windows)
    items=prepare_tasks(tok,a.suite,a.limit,a.eval_seed,a.device,max(512,a.context),a.fold)
    report={"version":"0.10","status":"evaluating","model":meta["model"],"variant":meta["variant"],
            "recipe":meta["recipe"],"parameter_counts":meta["parameter_counts"],"actual_tokens":meta["actual_tokens"],
            "train_protocol":meta["protocol"],"train_data_sha256":meta.get("train_data_sha256"),
            "evaluation":{"device":torch.device(a.device).type,"dtype":a.dtype,"threads":a.threads,"corpus":a.corpus,
                          "suite":a.suite,"limit":a.limit,"windows":a.windows,"context":a.context,"prompts":a.prompts,
                          "prompt_tokens":a.prompt_tokens,"tokens":a.tokens,"repeats":a.repeats,
                          "eval_seed":a.eval_seed,"fold":a.fold,"test_data_sha256":digest(heldout),"task_data_sha256":tasks_digest(items)},
            "hardware":hardware(a.device),
            "backend":"compact_pytorch_gemm" if layers10(model) else "dense_pytorch",
            "notes":"CUDA peak decode allocation excludes model loading; CPU process high-water RSS includes loading and construction. Not directly comparable."}
    write_report(a.output,report)
    full,ids=evaluate(model,tok,items,heldout,a)
    report["full"]=full;write_report(a.output,report)
    if a.controller_file:
        if not layers10(model):
            p.error("controller requires spectral projections")
        path=Path(a.controller_file)
        if a.fit_controller:
            calib=packed_windows(tok,a.corpus,"validation",a.calibration_windows,a.context,a.eval_seed)
            s=fit_controller(model,calib,a.device,a.controller_delta)
            s.update({"calibration_sha256":digest(calib),"model":meta["model"],"variant":meta["variant"],
                      "actual_tokens":meta["actual_tokens"],"training_seed":meta["protocol"].get("seed"),
                      "recipe":meta["recipe"],"calibration_dtype":a.dtype})
            write_report(str(path),s)
        else:
            s=json.loads(path.read_text())
            if (s["model"],s["variant"],s["actual_tokens"],s["training_seed"],s["recipe"])!=(meta["model"],meta["variant"],meta["actual_tokens"],meta["protocol"].get("seed"),meta["recipe"]):
                raise ValueError("controller/checkpoint mismatch")
        routed,other=evaluate(model,tok,items,heldout,a,Controller(s,a.device))
        report["controller"]={**s,"result":routed,"speedup_vs_full":routed["tps"]/full["tps"],
                             "exact_sequence_rate_vs_full":sum(x==y for x,y in zip(ids,other))/len(ids)}
    report["status"]="completed"
    write_report(a.output,report)
    print(json.dumps({"model":report["model"],"variant":report["variant"],"full":report["full"],
                      "controller":report.get("controller")},indent=2),flush=True)


if __name__=="__main__":
    main()
