"""Train native delta-spectral and parameter-matched dense hybrid controls."""
import argparse
from dataclasses import asdict
import math
from pathlib import Path
import torch
from .v10 import MODELS
from .v10_data import packed_windows,digest
from .v10_train import train
from .v11_delta import family_config,build_delta,DeltaMixer
from .smol_benchmark import write_report


def save(model,tok,meta,folder):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=False)
    tok.save_pretrained(folder)
    torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()},folder/"weights.pt")
    write_report(str(folder/"metadata.json"),meta)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",choices=MODELS,default="smol")
    p.add_argument("--variant",choices=("delta-spectral","delta-dense-matched","delta-dense-full"),required=True)
    p.add_argument("--device",default="cuda:0");p.add_argument("--threads",type=int,default=4)
    p.add_argument("--precision",choices=("float32","bfloat16"),default="bfloat16")
    p.add_argument("--tokens",type=int,default=10_000_000);p.add_argument("--milestones",type=int,nargs="*",default=[5_000_000])
    p.add_argument("--context",type=int,default=256);p.add_argument("--batch",type=int,default=2)
    p.add_argument("--k",type=int,default=32);p.add_argument("--rank",type=int,default=32)
    p.add_argument("--attention-every",type=int,default=4);p.add_argument("--chunk",type=int,default=32)
    p.add_argument("--seed",type=int,default=42);p.add_argument("--data-seed",type=int,default=1729)
    p.add_argument("--lr",type=float,default=2e-4);p.add_argument("--corpus",choices=("wikitext103","synthetic"),default="wikitext103")
    p.add_argument("--tiny",action="store_true");p.add_argument("--checkpoint",required=True);p.add_argument("--output",required=True)
    a=p.parse_args()
    if min(a.tokens,a.context-1,a.batch,a.threads)<1 or a.lr<=0:p.error("invalid training budget")
    milestones=sorted(set(a.milestones+[a.tokens]))
    if milestones[0]<1 or milestones[-1]!=a.tokens:p.error("invalid milestones")
    torch.set_num_threads(a.threads);torch.set_float32_matmul_precision("highest")
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(MODELS[a.model],trust_remote_code=False)
    cfg=family_config(a.model,a.k,a.rank,a.attention_every,a.chunk,a.tiny)
    model,counts=build_delta(cfg,a.variant,a.seed)
    base={"version":"0.11","architecture":"delta-spectral-hybrid","model":a.model,"variant":a.variant,
          "delta_config":asdict(model.config),"parameter_counts":counts,"protocol":{"tokens":a.tokens,
          "milestones":milestones,"context":a.context,"batch":a.batch,"seed":a.seed,"data_seed":a.data_seed,
          "precision":a.precision,"corpus":a.corpus,"lr":a.lr,"tiny":a.tiny,"k":a.k,
          "rank":a.rank,"attention_every":a.attention_every,"chunk":a.chunk},
          "delta_layers":sum(isinstance(m,DeltaMixer) for m in model.modules())}
    print(f"{a.variant}: {counts}; delta layers={base['delta_layers']}/{model.config.layers}",flush=True)
    data=packed_windows(tok,a.corpus,"train",math.ceil(a.tokens/a.context)+len(milestones),a.context+1,a.data_seed)
    report={**base,"train_data_sha256":digest(data),"status":"training","history":[]}
    write_report(a.output,report)
    model=model.to(a.device,dtype=torch.float32)
    def progress(row,checkpoint):
        report["latest"]=row;report["history"].append(row)
        if checkpoint:
            save(model,tok,{**report,"status":"checkpoint","actual_tokens":row["tokens"]},
                 f"{a.checkpoint}-{row['tokens']}")
        write_report(a.output,report)
    train(model,data,a.tokens,a.context,a.batch,a.device,a.precision,a.lr,progress,milestones)
    report["status"]="completed";write_report(a.output,report)


if __name__=="__main__":main()
