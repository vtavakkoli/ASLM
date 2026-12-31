"""CPU numerical check of the actual 376M-size model, not an actual quality benchmark."""
import json
import time
import torch
from aslm.v17_config import make_spec, student_counts
from aslm.v17_model import StudentLM


def main():
    torch.set_num_threads(4)
    torch.manual_seed(42)
    start=time.monotonic()
    c=make_spec()
    m=StudentLM(c).eval()
    n=sum(p.numel() for p in m.parameters())
    assert n==student_counts(c)["trainable_parameters"]
    with torch.inference_mode():
        x=torch.tensor([[10,20,30,40]])
        a=m(x,logits_to_keep=1).logits
        b=m(x[:,:-1],use_cache=True,logits_to_keep=1)
        z=m(x[:,-1:],use_cache=True,past_key_values=b.past_key_values,logits_to_keep=1).logits
        rms=float((a-z).square().mean().sqrt()/a.square().mean().sqrt())
        same=bool(torch.equal(a.argmax(-1),z.argmax(-1)))
        assert torch.isfinite(a).all() and rms<.003 and same
    print(json.dumps({"actual_parameters":n,"all_24_layers":len(m.blocks)==24,
                      "logits_shape":list(a.shape),"cache_relative_rms":rms,
                      "cache_top1_equal":same,"elapsed_seconds":time.monotonic()-start},indent=2))


if __name__=="__main__":
    main()
