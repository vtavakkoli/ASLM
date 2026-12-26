"""Balanced four-choice companion benchmark to avoid strict answer-format floor effects."""
import argparse
from dataclasses import asdict
import json
import time
import torch
from .fast50 import selected, options_for
from .smol import Recipe, convert_model, storage_report
from .smol_benchmark import MODEL, sync, write_report


def prepare_choice(tokenizer,category,question,answer,index,device):
    options,label=options_for(category,question,answer,index)
    text=question+"\n"+"\n".join(f"{letter}. {value}" for letter,value in zip("ABCD",options))
    text+="\nAnswer with only the letter of the correct option."
    if getattr(tokenizer,"chat_template",None):
        text=tokenizer.apply_chat_template([{"role":"user","content":text}],tokenize=False,
                                           add_generation_prompt=True)
    else:
        text += "\nAnswer:"
    ids=tokenizer(text,return_tensors="pt",add_special_tokens=False).input_ids.to(device)
    prefix="" if text.endswith((" ","\n")) else " "
    labels=[tokenizer(prefix+c,add_special_tokens=False).input_ids for c in "ABCD"]
    if any(not x for x in labels):
        raise ValueError("empty choice label encoding")
    return ids,labels,label


@torch.inference_mode()
def score_choice(model,example,device):
    ids,labels,correct=example
    sync(device)
    start=time.perf_counter()
    if all(len(x)==1 for x in labels) and len({x[0] for x in labels})==4:
        # All choices under exactly the same prompt; no generation formatting.
        logits=model(input_ids=ids,use_cache=False).logits[0,-1].float()
        scores=logits[torch.tensor([x[0] for x in labels],device=device)]
    else:
        scores=[]
        for label in labels:
            suffix=torch.tensor([label],device=device)
            seq=torch.cat((ids,suffix),dim=1)
            p=ids.shape[1]
            logits=model(input_ids=seq,use_cache=False).logits[:,p-1:p+suffix.shape[1]-1].float()
            scores.append(logits.log_softmax(-1).gather(-1,suffix.unsqueeze(-1)).sum()/len(label))
        scores=torch.stack(scores)
    sync(device)
    elapsed=time.perf_counter()-start
    prob=scores.softmax(-1)
    pred=int(prob.argmax())
    return {"prediction":pred,"correct":pred==correct,"seconds":elapsed,
            "correct_probability":float(prob[correct]),"nll":float(-prob[correct].clamp_min(1e-30).log())}


def choice_summary(rows):
    n=len(rows)
    b=[r["baseline"] for r in rows];s=[r["aslm"] for r in rows]
    return {"completed":n,"baseline_choice_accuracy":sum(x["correct"] for x in b)/n,
            "aslm_choice_accuracy":sum(x["correct"] for x in s)/n,
            "choice_regressions":sum(x["correct"] and not y["correct"] for x,y in zip(b,s)),
            "choice_improvements":sum(y["correct"] and not x["correct"] for x,y in zip(b,s)),
            "choice_agreement":sum(x["prediction"]==y["prediction"] for x,y in zip(b,s))/n,
            "baseline_choice_nll":sum(x["nll"] for x in b)/n,
            "aslm_choice_nll":sum(x["nll"] for x in s)/n}


def main():
    from transformers import AutoModelForCausalLM,AutoTokenizer
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",default=MODEL)
    p.add_argument("--device",default="cuda:0")
    p.add_argument("--dtype",choices=("float32","bfloat16"),default="float32")
    p.add_argument("--scope",choices=("all","mlp","attention"),default="mlp")
    p.add_argument("--k",type=int,default=48)
    p.add_argument("--tile",type=int,default=8)
    p.add_argument("--backend",choices=("auto","gemm","coo","csr","triton"),default="auto")
    p.add_argument("--no-quantize",action="store_true")
    p.add_argument("--prefill-gemm",action="store_true")
    p.add_argument("--limit",type=int,default=50)
    p.add_argument("--output",required=True)
    a=p.parse_args()
    torch.set_float32_matmul_precision("highest")
    model=AutoModelForCausalLM.from_pretrained(a.model,torch_dtype=getattr(torch,a.dtype),
          trust_remote_code=False,attn_implementation="sdpa").to(a.device).eval()
    tok=AutoTokenizer.from_pretrained(a.model,trust_remote_code=False)
    recipe=Recipe(a.tile,a.k,a.scope,a.backend,not a.no_quantize,a.prefill_gemm)
    items=[(cat,prepare_choice(tok,cat,q,ans,i,a.device)) for i,(cat,q,ans) in enumerate(selected(a.limit))]
    b=[]
    for i,(_,example) in enumerate(items,1):
        b.append(score_choice(model,example,a.device))
        if i%10==0 or i==len(items):
            print(f"Choice dense {i}/{len(items)}",flush=True)
    convert_model(model,recipe,lambda i,n:print(f"Convert {i}/{n}",flush=True))
    report={"suite":"FastEval-50 four-choice companion","recipe":asdict(recipe),"rows":[]}
    for i,(cat,example) in enumerate(items,1):
        x=score_choice(model,example,a.device)
        report["rows"].append({"case":i,"category":cat,"baseline":b[i-1],"aslm":x})
        report["summary"]={**choice_summary(report["rows"]),"expected":a.limit}
        report["storage"]=storage_report(model)
        if i%10==0 or i==len(items):
            print(f"Choice ASLM {i}/{len(items)} "+json.dumps(report["summary"]),flush=True)
            write_report(a.output,report)
    for cat in sorted({r["category"] for r in report["rows"]}):
        report.setdefault("categories",{})[cat]=choice_summary([r for r in report["rows"] if r["category"]==cat])
    write_report(a.output,report)
    print(json.dumps(report["summary"],indent=2),flush=True)


if __name__=="__main__":
    main()
