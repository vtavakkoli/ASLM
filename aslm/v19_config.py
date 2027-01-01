"""Larger native student of the pinned Qwen3.5-9B text-only causal LM."""
from dataclasses import replace,asdict
import argparse
import json
from .v18_config import GlobalSpectralSpec,spectral_counts,make_spec as tiny_spec

TEACHER="Qwen/Qwen3.5-9B"
REVISION="c202236235762e1c871ad0ccb60c8ee5ba337b9a"
TEACHER_PARAMETERS=8_953_803_264  # AutoModelForCausalLM meta instantiation, Transformers 5.16.1
TEACHER_LAYERS=32
TRANSFORMERS="5.16.1"
BUDGET=TEACHER_PARAMETERS//5


def make_spec(vocab_size=248320,*,tiny=False,global_rank=64,rope=True,learned_support=True):
    if tiny:return tiny_spec(vocab_size,tiny=True,global_rank=8,rope=rope,learned_support=learned_support)
    c=GlobalSpectralSpec(vocab_size=vocab_size,dim=3072,layers=32,heads=24,kv_heads=6,
                         head_dim=96,global_rank=global_rank,ff=64,delta_rank=64,
                         embedding_rank=768,attention_every=4,chunk=32,k=32,
                         rope=rope,learned_support=learned_support)
    n=spectral_counts(c)["trainable_parameters"]
    per64=spectral_counts(replace(c,ff=128))["trainable_parameters"]-n
    if n>BUDGET:raise ValueError("base geometry exceeds budget")
    return replace(c,ff=64*(1+(BUDGET-n)//per64))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--global-rank",type=int,default=64)
    a=p.parse_args()
    c=make_spec(global_rank=a.global_rank);n=spectral_counts(c)
    print(json.dumps({"teacher":TEACHER,"revision":REVISION,"teacher_text_parameters":TEACHER_PARAMETERS,
                      "architecture":asdict(c),"counts":n,"reduction":1-n["trainable_parameters"]/TEACHER_PARAMETERS,
                      "BF16_parameter_bytes":2*n["trainable_parameters"],
                      "FP32_Adam_training_arrays_bytes":16*n["trainable_parameters"]},indent=2))


if __name__=="__main__":main()
