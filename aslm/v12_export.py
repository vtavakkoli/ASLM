"""Consolidate native sharded checkpoints into the existing ASLM portable format."""
import argparse
import json
from pathlib import Path
import shutil
import torch
import torch.distributed.checkpoint as dcp
from .v11_delta import DeltaSpectralLM,DeltaConfig
from .smol_benchmark import write_report
from .v12_checkpoints import complete


def export(checkpoint,output,dtype="float32"):
    checkpoint=Path(checkpoint);output=Path(output)
    meta=complete(checkpoint)
    if meta is None:raise ValueError("checkpoint is incomplete or its weights have been retired")
    model=DeltaSpectralLM(DeltaConfig(**meta["delta_config"]))
    # Distributed checkpoints permit loading a subset of saved keys into
    # a single-device tensor state, without recreating optimizer moments.
    state={"training":{"model":model.state_dict()}}
    dcp.load(state,checkpoint_id=str(checkpoint/"shards"))
    model.load_state_dict(state["training"]["model"],strict=True)
    model.to(dtype=getattr(torch,dtype))
    output.mkdir(parents=True,exist_ok=False)
    for f in (checkpoint/"tokenizer").iterdir():
        if f.is_file():shutil.copy2(f,output/f.name)
    torch.save(model.state_dict(),output/"weights.pt")
    write_report(output/"metadata.json",{**meta,"export_dtype":dtype})
    print(f"Portable native checkpoint: {output.name}",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",required=True);p.add_argument("--output",required=True)
    p.add_argument("--dtype",choices=("float32","bfloat16"),default="float32")
    a=p.parse_args();export(a.checkpoint,a.output,a.dtype)


if __name__=="__main__":main()
