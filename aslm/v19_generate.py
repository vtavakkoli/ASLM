"""Generate from the native V19 checkpoint; only the teacher tokenizer is loaded."""
import argparse
import torch
from .v19_config import TEACHER,REVISION,BUDGET
from .v18_config import GlobalSpectralSpec,spectral_counts
from .v18_model import GlobalSpectralLM
from .v17_generate import complete


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",required=True);p.add_argument("--prompt",required=True)
    p.add_argument("--tokens",type=int,default=128);p.add_argument("--device",default="cuda:0")
    p.add_argument("--precision",choices=("auto","bfloat16","float16"),default="auto")
    a=p.parse_args()
    from transformers import AutoTokenizer
    d=torch.device(a.device)
    payload=torch.load(a.checkpoint,map_location="cpu",weights_only=True)
    c=GlobalSpectralSpec(**payload["config"])
    arch=payload.get("architecture","v19")
    if arch=="v191":
        from .v191_model import AllSpectralLM,counts
        factory=AllSpectralLM
    elif arch=="v19":
        factory=GlobalSpectralLM;counts=spectral_counts
    else:raise ValueError("unknown checkpoint architecture")
    if payload["revision"]!=REVISION or counts(c)["trainable_parameters"]>BUDGET:
        raise ValueError("unexpected V19 checkpoint")
    m=factory(c);m.load_state_dict(payload["state"],strict=True);del payload
    if arch=="v191":
        torch.set_float32_matmul_precision("highest")
        if d.type=="cuda":torch.backends.cuda.matmul.allow_tf32=False
    dtype=torch.float32
    if d.type=="cuda":
        from .v193_precision import probe
        dtype,info=probe(d,a.precision)
        print("GPU precision:",info["precision"])
    m=m.to(device=d,dtype=dtype).eval()
    tok=AutoTokenizer.from_pretrained(TEACHER,revision=REVISION,trust_remote_code=False)
    print(a.prompt+complete(m,tok,a.prompt,a.tokens,d))


if __name__=="__main__":main()
