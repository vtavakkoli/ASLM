"""Interactive text generation from a locally trained ASLM checkpoint."""
import argparse
import torch
from .v11_benchmark import load_any
from .v11_ops import optimize
from .v11_delta import DeltaSpectralLM


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",required=True);p.add_argument("--prompt",required=True)
    p.add_argument("--tokens",type=int,default=32);p.add_argument("--device",default="cpu")
    p.add_argument("--dtype",choices=("float32","bfloat16"),default="float32")
    p.add_argument("--backend",choices=("reference","cpu-native","cuda-gather","cuda-fused","int8"),default="reference")
    p.add_argument("--delta-backend",choices=("torch","triton"),default="torch")
    p.add_argument("--threads",type=int,default=4)
    a=p.parse_args();torch.set_num_threads(a.threads)
    model,tok,meta=load_any(a.checkpoint,a.device,getattr(torch,a.dtype))
    if isinstance(model,DeltaSpectralLM):model.delta_backend(a.delta_backend)
    report=optimize(model,a.backend,meta["variant"],a.device,getattr(torch,a.dtype))
    if report["failures"]:raise RuntimeError("operator audit failed")
    ids=tok(a.prompt,return_tensors="pt").input_ids.to(a.device)
    with torch.inference_mode():
        out=model.generate(input_ids=ids,max_new_tokens=a.tokens,min_new_tokens=a.tokens,do_sample=False,
                           attention_mask=torch.ones_like(ids),use_cache=True,pad_token_id=tok.eos_token_id)
    print(tok.decode(out[0],skip_special_tokens=True))


if __name__=="__main__":main()
