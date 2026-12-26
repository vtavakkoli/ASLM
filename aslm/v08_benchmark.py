"""V0.8 paired task, held-out NLL, fixed-length decode and storage evaluation."""
import argparse
import copy
from dataclasses import asdict
import gc
import json
import math
import statistics
import time
import torch
from torch.nn import functional as F
from .smol_benchmark import MODEL, sync, write_report
from .smol import model_tensor_bytes
from .v08 import Recipe08, calibrate, make_plan, convert, pack_all, storage08, save08, names_for
from .v08_data import windows, prepare_tasks
from .v08_train import distill


@torch.inference_mode()
def score_task(model,item):
    category,p,choices,correct=item
    vals=[]; raw=[]
    for choice in choices:
        a=torch.tensor([choice],device=p.device)
        seq=torch.cat((p,a),1)
        logits=model(input_ids=seq,use_cache=False).logits[:,p.shape[1]-1:-1].float()
        nll=F.cross_entropy(logits.reshape(-1,logits.shape[-1]),a.flatten(),reduction="sum").item()
        raw.append(-nll); vals.append(-nll/len(choice))
    pred=max(range(len(vals)),key=vals.__getitem__)
    raw_pred=max(range(len(raw)),key=raw.__getitem__)
    prob=torch.tensor(vals).log_softmax(-1)
    return {"category":category,"prediction":pred,"correct":pred==correct,
            "raw_correct":raw_pred==correct,"choice_nll":float(-prob[correct]),
            "answer_nll":-vals[correct],"answer_tokens":len(choices[correct])}


@torch.inference_mode()
def language_score(model,batches,progress):
    loss=0.; correct=0; count=0
    for i,ids in enumerate(batches,1):
        logits=model(input_ids=ids,use_cache=False).logits[:,:-1].float()
        target=ids[:,1:]
        loss+=F.cross_entropy(logits.reshape(-1,logits.shape[-1]),target.reshape(-1),reduction="sum").item()
        correct+=int((logits.argmax(-1)==target).sum()); count+=target.numel()
        if i%10==0 or i==len(batches):
            print(f"{progress} LM {i}/{len(batches)} nll={loss/count:.4f}",flush=True)
    return {"nll":loss/count,"perplexity":math.exp(min(loss/count,80)),
            "accuracy":correct/count,"tokens":count,"windows":len(batches)}


@torch.inference_mode()
def decode(model,tokenizer,prompt,num_tokens,repeats,device):
    times=[]; first=None; stable=True
    for _ in range(repeats):
        sync(device);start=time.perf_counter()
        seq=model.generate(input_ids=prompt,attention_mask=torch.ones_like(prompt),do_sample=False,
                    min_new_tokens=num_tokens,max_new_tokens=num_tokens,use_cache=True,
                    pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id)
        sync(device);times.append(time.perf_counter()-start)
        ids=seq[0,prompt.shape[1]:].tolist()
        if len(ids)!=num_tokens:
            raise RuntimeError("fixed-length generation failed")
        if first is None:
            first=ids
        else:
            stable &= first==ids
    return {"tokens":num_tokens,"seconds":statistics.median(times),"ids":first,"stable":stable}


def eval_model(model,tokenizer,examples,heldout,args,label,report=None):
    rows={}
    for name,items in examples.items():
        vals=[];start=time.monotonic()
        for i,item in enumerate(items,1):
            vals.append(score_task(model,item))
            if i%10==0 or i==len(items):
                print(f"{label} {name} {i}/{len(items)} accuracy={sum(x['correct'] for x in vals)/i:.2%} ETA={(time.monotonic()-start)/i*(len(items)-i):.0f}s",flush=True)
        rows[name]=vals
    lm=language_score(model,heldout,label)
    # Force equal new-token counts; prevent quality-related EOS differences confounding speed.
    prompts=[x[:,:min(args.prompt_tokens,x.shape[1]-1)] for x in heldout[:args.prompts]]
    decode(model,tokenizer,prompts[0],min(4,args.tokens),1,args.device)
    if str(args.device).startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(args.device)
    dec=[]
    for i,p in enumerate(prompts,1):
        dec.append(decode(model,tokenizer,p,args.tokens,args.repeats,args.device))
        print(f"{label} fixed decode {i}/{len(prompts)}",flush=True)
    peak=torch.cuda.max_memory_allocated(args.device) if str(args.device).startswith("cuda") else None
    return {"tasks":rows,"lm":lm,"decode":dec,"peak_cuda_bytes":peak}


def task_summary(rows):
    n=len(rows)
    return {"completed":n,"accuracy":sum(x["correct"] for x in rows)/n,
            "raw_accuracy":sum(x["raw_correct"] for x in rows)/n,
            "choice_nll":sum(x["choice_nll"] for x in rows)/n,
            "answer_nll":sum(x["answer_nll"]*x["answer_tokens"] for x in rows)/sum(x["answer_tokens"] for x in rows)}


def summarize(data):
    ds=data["decode"]
    return {"tasks":{k:task_summary(v) for k,v in data["tasks"].items()},
            "lm":data["lm"],"tps":sum(x["tokens"] for x in ds)/sum(x["seconds"] for x in ds),
            "seconds":sum(x["seconds"] for x in ds),"generated_tokens":sum(x["tokens"] for x in ds),
            "all_repeats_stable":all(x["stable"] for x in ds),"peak_cuda_bytes":data["peak_cuda_bytes"]}


def compare(base,student):
    b=summarize(base);s=summarize(student)
    tasks={}
    for name in base["tasks"]:
        x=base["tasks"][name];y=student["tasks"][name]
        tasks[name]={"baseline_accuracy":b["tasks"][name]["accuracy"],"aslm_accuracy":s["tasks"][name]["accuracy"],
             "regressions":sum(a["correct"] and not c["correct"] for a,c in zip(x,y)),
             "improvements":sum(c["correct"] and not a["correct"] for a,c in zip(x,y)),
             "agreement":sum(a["prediction"]==c["prediction"] for a,c in zip(x,y))/len(x),
             "answer_nll_delta":s["tasks"][name]["answer_nll"]-b["tasks"][name]["answer_nll"]}
    exact=sum(x["ids"]==y["ids"] for x,y in zip(base["decode"],student["decode"]))
    return {"baseline":b,"aslm":s,"task_comparison":tasks,"speedup":s["tps"]/b["tps"],
            "generation_exact_rate":exact/len(base["decode"]),"all_exact":exact==len(base["decode"]),
            "lm_nll_delta":s["lm"]["nll"]-b["lm"]["nll"],
            "no_observed_task_regressions":all(v["regressions"]==0 for v in tasks.values()),
            "eligible_for_exact_speedup_claim":exact==len(base["decode"]) and b["all_repeats_stable"] and s["all_repeats_stable"]}


def load_model(args,device):
    from transformers import AutoModelForCausalLM
    if args.dense_int8:
        if not str(device).startswith("cuda"):
            raise ValueError("optimized dense INT8 reference requires CUDA")
        from transformers import BitsAndBytesConfig
        return AutoModelForCausalLM.from_pretrained(args.model,trust_remote_code=False,
            quantization_config=BitsAndBytesConfig(load_in_8bit=True),device_map={"":str(device)},
            torch_dtype=torch.float16,attn_implementation="sdpa").eval()
    return AutoModelForCausalLM.from_pretrained(args.model,torch_dtype=getattr(torch,args.dtype),
        trust_remote_code=False,attn_implementation="sdpa").to(device).eval()


def run(args):
    from transformers import AutoTokenizer
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("highest")
    device=torch.device(args.device)
    if args.dense_int8 and not args.reference_only:
        raise ValueError("INT8 is an independent dense reference, not a conversion source")
    tokenizer=AutoTokenizer.from_pretrained(args.model,trust_remote_code=False)
    teacher=load_model(args,device)
    params=sum(p.numel() for p in teacher.parameters())
    dense_bytes=model_tensor_bytes(teacher)
    report={"version":"0.8","model":"SmolLM2-135M-Instruct" if args.model==MODEL else "custom_model",
            "parameters":params,"dtype":"bitsandbytes-int8" if args.dense_int8 else args.dtype,
            "dense_tensor_bytes":dense_bytes,"corpus":args.corpus,"suite":args.suite,
            "evaluation":{"limit":args.limit,"windows":args.windows,"context":args.context,
                "prompts":args.prompts,"prompt_tokens":args.prompt_tokens,"tokens":args.tokens,
                "repeats":args.repeats,"seed":args.seed,"eval_fold":args.eval_fold},"status":"baseline"}
    write_report(args.output,report)
    heldout=windows(tokenizer,args.corpus,"test",args.windows,args.context,args.seed,device,skip=args.eval_fold*args.windows)
    examples=prepare_tasks(tokenizer,args.suite,args.limit,args.seed,device,max(args.context,512),args.eval_fold)
    base=eval_model(teacher,tokenizer,examples,heldout,args,"Dense")
    report["dense"]=summarize(base)
    if args.reference_only:
        report["status"]="completed"
        write_report(args.output,report)
        print(json.dumps(report["dense"],indent=2),flush=True)
        return
    r=Recipe08(8,args.k,args.scope,args.selection,args.adaptive,args.min_k,
               not args.no_quantize,args.backend,args.persistent,not args.no_qat)
    report["recipe"]=asdict(r);report["status"]="calibrating"
    write_report(args.output,report)
    train=windows(tokenizer,args.corpus,"train",
                  args.calibration+args.steps,args.context,args.seed,device)
    moments=calibrate(teacher,r,train[:args.calibration]) if r.selection=="activation" else {}
    plan=make_plan(teacher,r,moments)
    report["layer_budgets"]={k.rsplit(".",1)[-1]:{} for k in plan}
    for name,k in plan.items():
        typ=name.rsplit(".",1)[-1];d=report["layer_budgets"][typ]
        d[str(k)]=d.get(str(k),0)+1
    student=copy.deepcopy(teacher)
    convert(student,r,plan,moments)
    del moments
    report["status"]="distilling"
    report["train"]={"steps":args.steps,"calibration_windows":args.calibration,"train_windows":args.steps,
                     "lr":args.lr,"temperature":args.temperature,"hidden_weight":args.hidden_weight}
    write_report(args.output,report)
    def progress(row):
        report["distillation_latest"]=row
        write_report(args.output,report)
    history=distill(teacher,student,train[args.calibration:],args.steps,args.lr,args.temperature,
                    args.hidden_weight,args.ce_weight,r.persistent,progress)
    report["distillation_history"]=history
    del teacher,train
    gc.collect()
    if device.type=="cuda":
        torch.cuda.empty_cache()
    pack_all(student)
    report["status"]="evaluating"
    report["storage"]=storage08(student)
    write_report(args.output,report)
    if args.save_model:
        save08(student,tokenizer,r,plan,args.save_model)
    result=eval_model(student,tokenizer,examples,heldout,args,"ASLM")
    report["summary"]=compare(base,result)
    report["storage"]=storage08(student)
    # No generated IDs, prompt text or raw dataset examples persisted.
    report["status"]="completed"
    write_report(args.output,report)
    print(json.dumps(report["summary"],indent=2),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",default=MODEL)
    p.add_argument("--device",default="cuda:0")
    p.add_argument("--dtype",choices=("float32","bfloat16"),default="float32")
    p.add_argument("--k",type=int,default=56)
    p.add_argument("--scope",choices=("all","mlp","attention"),default="mlp")
    p.add_argument("--selection",choices=("activation","magnitude"),default="activation")
    p.add_argument("--adaptive",action="store_true")
    p.add_argument("--persistent",action="store_true")
    p.add_argument("--min-k",type=int,default=16)
    p.add_argument("--backend",choices=("auto","tile","gemm"),default="auto")
    p.add_argument("--no-quantize",action="store_true")
    p.add_argument("--no-qat",action="store_true")
    p.add_argument("--corpus",choices=("wikitext","synthetic"),default="wikitext")
    p.add_argument("--suite",choices=("fast50","all"),default="fast50")
    p.add_argument("--calibration",type=int,default=16)
    p.add_argument("--steps",type=int,default=50)
    p.add_argument("--lr",type=float,default=2e-4)
    p.add_argument("--temperature",type=float,default=2.)
    p.add_argument("--hidden-weight",type=float,default=.1)
    p.add_argument("--ce-weight",type=float,default=.2)
    p.add_argument("--context",type=int,default=128)
    p.add_argument("--windows",type=int,default=50)
    p.add_argument("--limit",type=int,default=50)
    p.add_argument("--prompts",type=int,default=5)
    p.add_argument("--prompt-tokens",type=int,default=64)
    p.add_argument("--tokens",type=int,default=64)
    p.add_argument("--repeats",type=int,default=2)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--eval-fold",type=int,default=0,help="disjoint held-out task samples/windows at fixed seed and sizes")
    p.add_argument("--reference-only",action="store_true")
    p.add_argument("--dense-int8",action="store_true")
    p.add_argument("--output",required=True)
    p.add_argument("--save-model")
    a=p.parse_args()
    if not 1<=a.limit<=50 or a.context<2 or min(a.windows,a.prompts,a.prompt_tokens,a.tokens,a.repeats)<1 or a.prompts>a.windows:
        p.error("invalid evaluation sizes")
    if min(a.calibration,a.steps,a.eval_fold)<0 or (a.selection=="activation" and a.calibration<1 and not a.reference_only):
        p.error("activation selection requires positive calibration windows")
    if min(a.lr,a.temperature)<=0 or min(a.hidden_weight,a.ce_weight)<0:
        p.error("invalid distillation weights")
    run(a)


if __name__=="__main__":
    main()
