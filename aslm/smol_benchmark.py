"""Paired FastEval-50 for the pretrained dense model and ASLM conversion."""
import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import time
import statistics
import torch
from torch.nn import functional as F
from .smol import Recipe, convert_model, storage_report, model_tensor_bytes, save_packed
from .fast50 import selected, correct

MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"


def sync(device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize(device)


def write_report(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
    tmp.replace(path)


def prompt_for(tokenizer, question):
    q = question + " Answer with only the answer, no explanation."
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template([{"role":"user","content":q}],
                                              tokenize=False, add_generation_prompt=True)
    return "Question: " + q + "\nAnswer:"


@torch.inference_mode()
def answer_score(model, prompt, answer):
    seq = torch.cat((prompt, answer), dim=1)
    logits = model(input_ids=seq, use_cache=False).logits
    p = prompt.shape[1]
    scores = logits[:, p-1:p+answer.shape[1]-1].float()
    nll = float(F.cross_entropy(scores.flatten(0,1),answer.flatten(),reduction="sum"))
    return {"nll_sum":nll,"answer_tokens":answer.numel(),
            "answer_correct_tokens":int((scores.argmax(-1)==answer).sum())}


@torch.inference_mode()
def one(model, tokenizer, prompt, answer_ids, expected, tokens, repeats, device):
    output = None
    times = []
    stable = True
    for _ in range(repeats):
        sync(device)
        start = time.perf_counter()
        seq = model.generate(input_ids=prompt, attention_mask=torch.ones_like(prompt),
                             do_sample=False, max_new_tokens=tokens, use_cache=True,
                             pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None
                             else tokenizer.eos_token_id)
        sync(device)
        times.append(time.perf_counter()-start)
        ids = seq[0,prompt.shape[1]:].tolist()
        if output is not None:
            stable &= output==ids
        output=ids
    decoded=tokenizer.decode(output,skip_special_tokens=True)
    return {"ids":output,"correct":correct(decoded,expected),
            "tokens":len(output),"seconds":statistics.median(times),
            "stable":stable,**answer_score(model,prompt,answer_ids)}


def aggregate(rows, limit):
    n=len(rows)
    b=[r["baseline"] for r in rows]
    s=[r["aslm"] for r in rows]
    bt=sum(x["seconds"] for x in b); st=sum(x["seconds"] for x in s)
    bn=sum(x["answer_tokens"] for x in b); sn=sum(x["answer_tokens"] for x in s)
    nllb=sum(x["nll_sum"] for x in b)/bn
    nlls=sum(x["nll_sum"] for x in s)/sn
    ba=sum(x["correct"] for x in b)/n
    sa=sum(x["correct"] for x in s)/n
    return {"completed":n,"expected":limit,"baseline_accuracy":ba,"aslm_accuracy":sa,
            "accuracy_delta":sa-ba,"regressions":sum(x["correct"] and not y["correct"] for x,y in zip(b,s)),
            "improvements":sum(y["correct"] and not x["correct"] for x,y in zip(b,s)),
            "generation_exact_rate":sum(r["exact"] for r in rows)/n,
            "all_exact":all(r["exact"] for r in rows),"all_repeats_stable":all(x["stable"] for x in b+s),
            "baseline_tps":sum(x["tokens"] for x in b)/bt,"aslm_tps":sum(x["tokens"] for x in s)/st,
            "speedup":(sum(x["tokens"] for x in s)/st)/(sum(x["tokens"] for x in b)/bt),
            "latency_speedup":bt/st,
            "baseline_answer_nll":nllb,"aslm_answer_nll":nlls,
            "baseline_answer_token_accuracy":sum(x["answer_correct_tokens"] for x in b)/bn,
            "aslm_answer_token_accuracy":sum(x["answer_correct_tokens"] for x in s)/sn,
            "answer_nll_delta":nlls-nllb,
            "no_observed_task_regressions":n==limit and not any(x["correct"] and not y["correct"] for x,y in zip(b,s)),
            "eligible_for_exact_speedup_claim":n==limit and all(r["exact"] for r in rows) and all(x["stable"] for x in b+s)}


def public_row(index, category, baseline, spectral):
    # No prompt text, model output, IDs or local paths are persisted.
    return {"case":index,"category":category,"exact":baseline["ids"]==spectral["ids"],
            "baseline":{k:v for k,v in baseline.items() if k!="ids"},
            "aslm":{k:v for k,v in spectral.items() if k!="ids"}}


def run(a):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.manual_seed(42)
    torch.set_float32_matmul_precision("highest")
    device=torch.device(a.device)
    recipe=Recipe(a.tile,a.k,a.scope,a.backend,not a.no_quantize,a.prefill_gemm)
    model=AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=getattr(torch,a.dtype),
                                               trust_remote_code=False, attn_implementation="sdpa").to(device).eval()
    tokenizer=AutoTokenizer.from_pretrained(a.model,trust_remote_code=False)
    count=sum(p.numel() for p in model.parameters())
    dense_bytes=model_tensor_bytes(model)
    print(f"Loaded {count:,} parameters; model tensor bytes={dense_bytes:,}",flush=True)
    examples=[]
    for category,question,answer in selected(a.limit):
        text=prompt_for(tokenizer,question)
        p=tokenizer(text,return_tensors="pt",add_special_tokens=False).input_ids.to(device)
        continuation=answer if text.endswith((" ","\n")) else " "+answer
        target=tokenizer(continuation,return_tensors="pt",add_special_tokens=False).input_ids.to(device)
        examples.append((category,p,target,answer))
    report={"model":"SmolLM2-135M-Instruct" if a.model==MODEL else "custom_model",
            "parameters":count,"recipe":asdict(recipe),"dtype":a.dtype,
            "suite":"FastEval-50 standard; strict short-answer exact match",
            "dense_tensor_bytes":dense_bytes,"evaluation":{"limit":a.limit,"tokens":a.tokens,"repeats":a.repeats},
            "status":"baseline","rows":[]}
    write_report(a.output,report)
    baseline=[]
    _,p,t,ans=examples[0]
    one(model,tokenizer,p,t,ans,min(4,a.tokens),1,device)
    start=time.monotonic()
    if device.type=="cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for i,(category,p,t,ans) in enumerate(examples,1):
        baseline.append(one(model,tokenizer,p,t,ans,a.tokens,a.repeats,device))
        elapsed=time.monotonic()-start
        print(f"Dense {i}/{a.limit} correct={baseline[-1]['correct']} ETA={elapsed/i*(a.limit-i):.0f}s",flush=True)
        report["baseline_completed"]=i
        write_report(a.output,report)
    if device.type=="cuda":
        report["dense_peak_allocated_bytes"]=torch.cuda.max_memory_allocated(device)
    report["status"]="converting"
    write_report(a.output,report)
    start=time.monotonic()
    def progress(i,n):
        print(f"Convert {i}/{n} ETA={(time.monotonic()-start)/i*(n-i):.0f}s",flush=True)
    convert_model(model,recipe,progress)
    sync(device)
    report["conversion_seconds"]=time.monotonic()-start
    report["storage"]=storage_report(model)
    if a.save_model:
        save_packed(model,tokenizer,recipe,a.save_model,a.model)
    _,p,t,ans=examples[0]
    one(model,tokenizer,p,t,ans,min(4,a.tokens),1,device)
    if device.type=="cuda":
        torch.cuda.reset_peak_memory_stats(device)
    report["status"]="evaluating"
    start=time.monotonic()
    for i,(category,p,t,ans) in enumerate(examples,1):
        x=one(model,tokenizer,p,t,ans,a.tokens,a.repeats,device)
        report["rows"].append(public_row(i,category,baseline[i-1],x))
        s=aggregate(report["rows"],a.limit)
        report["summary"]=s
        report["storage"]=storage_report(model)
        if device.type=="cuda":
            report["aslm_peak_allocated_bytes"]=torch.cuda.max_memory_allocated(device)
        print(f"ASLM {i}/{a.limit} dense_acc={s['baseline_accuracy']:.2%} aslm_acc={s['aslm_accuracy']:.2%} exact={s['generation_exact_rate']:.2%} speedup={s['speedup']:.3f}x ETA={(time.monotonic()-start)/i*(a.limit-i):.0f}s",flush=True)
        write_report(a.output,report)
    report["status"]="completed"
    report["categories"]={c:aggregate([r for r in report["rows"] if r["category"]==c],
                                     sum(r["category"]==c for r in report["rows"]))
                          for c in sorted({r["category"] for r in report["rows"]})}
    write_report(a.output,report)
    print(json.dumps(report["summary"],indent=2),flush=True)
    # Full rank FP32 is a near-equivalent transform, require low teacher-answer drift.
    if a.k==a.tile**2 and a.no_quantize and abs(report["summary"]["answer_nll_delta"])>0.01:
        raise SystemExit("Full-rank numerical sanity check failed")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",default=MODEL)
    p.add_argument("--device",default="cuda:0")
    p.add_argument("--dtype",choices=("float32","bfloat16"),default="float32")
    p.add_argument("--tile",type=int,default=8)
    p.add_argument("--k",type=int,default=32)
    p.add_argument("--scope",choices=("all","mlp","attention"),default="mlp")
    p.add_argument("--backend",choices=("auto","triton","coo","csr","gemm"),default="auto")
    p.add_argument("--no-quantize",action="store_true")
    p.add_argument("--prefill-gemm",action="store_true")
    p.add_argument("--limit",type=int,default=50)
    p.add_argument("--tokens",type=int,default=24)
    p.add_argument("--repeats",type=int,default=1)
    p.add_argument("--output",required=True)
    p.add_argument("--save-model",help="optional folder for reusable ASLM checkpoint")
    a=p.parse_args()
    if not 1<=a.limit<=50 or min(a.tokens,a.repeats)<1:
        p.error("limit 1..50 and positive tokens/repeats required")
    run(a)


if __name__=="__main__":
    main()
