"""V0.10 from-scratch token-budget training, checkpoint milestones and AMP."""
import argparse
import hashlib
import json
import math
import time
from pathlib import Path
import torch
from torch.nn import functional as F
from .v10 import MODELS,build10,layers10
from .v10_data import packed_windows,digest
from .smol_benchmark import write_report,sync
from dataclasses import asdict


def save_checkpoint(model,tokenizer,meta,folder):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=False)
    model.config.save_pretrained(folder)
    tokenizer.save_pretrained(folder)
    model.generation_config.save_pretrained(folder)
    # CPU portable FP32 state and learned support; no expanded output weights.
    torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()},folder/"weights.pt")
    write_report(str(folder/"metadata.json"),meta)


def train(model,data,tokens,context,batch,device,precision,lr,callback,milestones):
    if tokens<=0 or context<2 or batch<1:
        raise ValueError("invalid training budget")
    model.train()
    params=[p for p in model.parameters() if p.requires_grad]
    ptype=torch.device(device).type
    opt=torch.optim.AdamW(params,lr=lr,weight_decay=.01,foreach=False,fused=ptype=="cuda")
    amp=precision=="bfloat16"
    if amp and ptype=="cuda" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA BF16 not supported")
    # FP32 parameter/optimizer master state, autocast for eligible operators.
    layers=layers10(model)
    initial=[m.support().detach().cpu() for m in layers]
    seen=0;steps=0;offset=0;start=time.monotonic();running=0.
    milestone=set(milestones)
    while seen<tokens:
        # Exact token budgets, even when not divisible by context*batch:
        # a final partial window is shortened without counting padding.
        next_target=min([x for x in milestone if x>seen]+[tokens])
        remaining=next_target-seen
        b=min(batch,max(1,remaining//context))
        length=min(context,remaining)
        if offset+b>len(data):
            raise RuntimeError("insufficient disjoint training windows")
        ids=data[offset:offset+b,:length+1].to(device,dtype=torch.long)
        offset+=b
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=ptype,dtype=torch.bfloat16,enabled=amp):
            logits=model(input_ids=ids[:,:-1],use_cache=False).logits
            loss=F.cross_entropy(logits.reshape(-1,logits.shape[-1]).float(),ids[:,1:].flatten())
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("nonfinite training loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params,1.)
        opt.step()
        consumed=b*length;seen+=consumed;steps+=1;running+=float(loss.detach())*consumed
        if steps==1 or steps%50==0 or seen in milestone:
            elapsed=time.monotonic()-start
            change=(sum(int((m.support().detach().cpu()!=v).sum()) for m,v in zip(layers,initial))/
                    max(1,sum(v.numel() for v in initial))) if layers else None
            row={"tokens":seen,"steps":steps,"last_loss":float(loss.detach()),"mean_nll":running/seen,
                 "seconds":elapsed,"eta_seconds":elapsed/max(seen,1)*(tokens-seen),
                 "support_rank_change_fraction":change}
            print(f"Train {seen:,}/{tokens:,} tokens | step {steps} | loss {row['last_loss']:.4f} | ETA {row['eta_seconds']:.0f}s",flush=True)
            callback(row,seen in milestone)
    model.eval()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",choices=MODELS,required=True)
    p.add_argument("--variant",choices=("native-learned","native-fixed","dense-matched","dense-full"),required=True)
    p.add_argument("--device",default="cuda:0")
    p.add_argument("--precision",choices=("float32","bfloat16"),default="bfloat16")
    p.add_argument("--tokens",type=int,default=5_000_000)
    p.add_argument("--milestones",type=int,nargs="*",default=[])
    p.add_argument("--context",type=int,default=256)
    p.add_argument("--batch",type=int,default=2)
    p.add_argument("--k",type=int,default=32)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--data-seed",type=int,default=1729)
    p.add_argument("--lr",type=float,default=2e-4)
    p.add_argument("--corpus",choices=("wikitext103","synthetic"),default="wikitext103")
    p.add_argument("--tiny",action="store_true")
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--output",required=True)
    a=p.parse_args()
    if min(a.tokens,a.context-1,a.batch,a.threads)<1 or a.lr<=0:
        p.error("invalid training settings")
    milestones=sorted(set(a.milestones+[a.tokens]))
    if milestones[0]<1 or milestones[-1]!=a.tokens:
        p.error("milestones must be positive and <= final tokens")
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    torch.set_float32_matmul_precision("highest")
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(MODELS[a.model],trust_remote_code=False)
    model,recipe,counts=build10(a.model,a.variant,a.k,a.seed,a.tiny)
    # At every milestone at most one extra partial window is needed.
    count_windows=math.ceil(a.tokens/a.context)+len(milestones)
    data=packed_windows(tokenizer,a.corpus,"train",count_windows,a.context+1,a.data_seed)
    report={"version":"0.10","status":"training","model":a.model,"variant":a.variant,"recipe":asdict(recipe) if recipe else None,
            "protocol":{"tokens":a.tokens,"milestones":milestones,"context":a.context,"batch":a.batch,"seed":a.seed,
                        "data_seed":a.data_seed,"precision":a.precision,"corpus":a.corpus,"lr":a.lr,"tiny":a.tiny,"k":a.k},
            "parameter_counts":counts,"train_data_sha256":digest(data),"history":[]}
    write_report(a.output,report)
    model=model.to(a.device,dtype=torch.float32)
    def progress(row,save):
        report["latest"]=row
        report["history"].append(row)
        if save:
            meta={**report,"status":"checkpoint","actual_tokens":row["tokens"]}
            save_checkpoint(model,tokenizer,meta,f"{a.checkpoint}-{row['tokens']}")
        write_report(a.output,report)
    train(model,data,a.tokens,a.context,a.batch,a.device,a.precision,a.lr,progress,milestones)
    report["status"]="completed"
    write_report(a.output,report)


if __name__=="__main__":
    main()
