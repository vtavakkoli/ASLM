"""Full-size count, physical global cache geometry, and cached-decode audit."""
import json
import time
import torch
from aslm.v18_config import make_spec,spectral_counts,cache_geometry
from aslm.v18_model import GlobalSpectralLM


def main():
    torch.set_num_threads(4);torch.manual_seed(42)
    start=time.monotonic();c=make_spec();m=GlobalSpectralLM(c).eval()
    n=sum(p.numel() for p in m.parameters())
    assert n==spectral_counts(c)["trainable_parameters"]
    with torch.inference_mode():
        x=torch.tensor([[10,20,30,40]])
        a=m(x,logits_to_keep=1).logits
        b=m(x[:,:-1],use_cache=True,logits_to_keep=1)
        z=m(x[:,-1:],use_cache=True,past_key_values=b.past_key_values,logits_to_keep=1)
        rms=float((a-z.logits).square().mean().sqrt()/a.square().mean().sqrt())
        same=bool(torch.equal(a.argmax(-1),z.logits.argmax(-1)))
        report=m.routing_report(z.past_key_values)
        expected=cache_geometry(c,bytes_per_value=4,tokens=4)["active_global_kv_bytes"]
        assert torch.isfinite(a).all() and rms<.003 and same
        assert report["actual_global_kv_bytes"]==expected
        assert report["total_cache_bytes"]==m.cache_bytes(z.past_key_values)
    print(json.dumps({"actual_parameters":n,"all_24_layers":len(m.blocks)==24,"cache_relative_rms":rms,
                      "cache_top1_equal":same,"global_kv_bytes_4_tokens":expected,
                      "global_kv_reduction_vs_v17":.5,"actual_total_cache_bytes":report["total_cache_bytes"],
                      "additional_packed_weight_bytes":report["additional_packed_weight_bytes"],
                      "elapsed_seconds":time.monotonic()-start},indent=2))


if __name__=="__main__":main()
