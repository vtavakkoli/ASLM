"""Standalone ASLM specifications: no pretrained configuration or weights."""
from dataclasses import dataclass,asdict
import argparse
import json


@dataclass(frozen=True)
class NativeSpec:
    vocab_size:int
    dim:int
    layers:int
    heads:int
    kv_heads:int
    head_dim:int
    ff:int
    delta_rank:int
    attention_every:int=4
    chunk:int=32
    k:int=32
    native_intermediates:bool=True
    direct_init:bool=True
    spectral:bool=True
    rope_theta:float=10000.


def spec(preset="2b",vocab_size=None):
    if preset=="2b":
        if vocab_size not in (None,65536):raise ValueError("2b requires a 65,536-entry vocabulary")
        return NativeSpec(65536,2560,40,20,5,128,10112,64)
    if preset=="tiny":
        return NativeSpec(vocab_size or 512,64,4,4,2,16,128,8,2,8)
    raise ValueError("invalid native preset")


def counts(c):
    """Exact parameter count for fixed support (no temporary model creation)."""
    def projection(n,m):return n*m*c.k//64 if c.spectral else n*m
    global_layers=sum((i+1)%c.attention_every==0 or i==c.layers-1 for i in range(c.layers))
    recurrence=c.layers-global_layers
    p=c.heads*c.delta_rank
    q=c.heads*c.head_dim;kv=c.kv_heads*c.head_dim
    embeddings=c.vocab_size*c.dim
    mlp=c.layers*(projection(c.dim,c.ff)*2+projection(c.ff,c.dim))
    delta=recurrence*(3*projection(c.dim,p)+projection(p,c.dim)+c.dim*2*c.heads+2*c.heads+c.delta_rank)
    attention=global_layers*(projection(c.dim,q)+2*projection(c.dim,kv)+projection(q,c.dim))
    norms=c.dim*(2*c.layers+1)
    return dict(trainable_parameters=embeddings+mlp+delta+attention+norms,
                embeddings=embeddings,spectral_ffn=mlp,delta=delta,global_attention=attention,norms=norms,
                delta_layers=recurrence,global_layers=global_layers)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--preset",choices=("2b","tiny"),default="2b")
    a=p.parse_args();c=spec(a.preset)
    n=counts(c)
    print(json.dumps({"config":asdict(c),"counts":n,
                      "fp32_adam_parameter_gradient_moments_bytes":16*n["trainable_parameters"],
                      "bf16_parameter_bytes":2*n["trainable_parameters"]},indent=2))


if __name__=="__main__":main()
