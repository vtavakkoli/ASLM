"""V0.18: budgeted global spectral routing plus native delta memory."""
from dataclasses import dataclass, replace, asdict
import argparse
import json
from .v17_config import StudentSpec, student_counts, BUDGET, TEACHER_PARAMETERS


@dataclass(frozen=True)
class GlobalSpectralSpec(StudentSpec):
    # head_dim is the candidate coordinate count, not the active KV width.
    head_dim: int = 64
    global_rank: int = 48
    rope: bool = True
    learned_support: bool = True
    routing_temperature: float = 1.

    def __post_init__(self):
        if self.head_dim % 8 or self.global_rank % 8 or not 8 <= self.global_rank <= self.head_dim:
            raise ValueError("global rank must be a multiple of eight within candidate head width")
        if self.heads % self.kv_heads or self.routing_temperature <= 0:
            raise ValueError("invalid frequency routing geometry")
        if not (self.spectral and self.direct_init and self.native_intermediates):
            raise ValueError("V18 requires native compact spectral projections")


def spectral_counts(c):
    n = student_counts(c)
    # Q/K/V use compact K32 input projections as in V17. The output bank
    # stores all candidate columns, from which only active columns are used.
    q = c.heads*c.head_dim
    extra = c.dim*q - c.dim*q*c.k//64
    routing = c.kv_heads*(c.head_dim//2) if c.learned_support else 0
    additional = n["global_layers"]*(extra+routing)
    n["trainable_parameters"] += additional
    n["global_attention"] += additional
    n["frequency_routing_parameters"] = n["global_layers"]*routing
    # Routing parameters are already included in global_attention.
    return n


def make_spec(vocab_size=248320, *, global_rank=48, rope=True, learned_support=True, tiny=False):
    if tiny:
        return GlobalSpectralSpec(vocab_size=vocab_size, dim=64, layers=4, heads=4, kv_heads=2,
                                  head_dim=16, ff=128, delta_rank=8, embedding_rank=16,
                                  attention_every=2, chunk=8, global_rank=8 if global_rank==48 else global_rank,
                                  rope=rope, learned_support=learned_support)
    c = GlobalSpectralSpec(vocab_size=vocab_size, ff=64, global_rank=global_rank,
                           rope=rope, learned_support=learned_support)
    first = spectral_counts(c)["trainable_parameters"]
    per64 = spectral_counts(replace(c,ff=128))["trainable_parameters"]-first
    if first>BUDGET:raise ValueError("vocabulary exceeds student budget")
    return replace(c,ff=64*(1+(BUDGET-first)//per64))


def cache_geometry(c, bytes_per_value=2, tokens=1, batch=1):
    """Logical resident global KV bytes, excluding recurrent state and scratch."""
    layers=spectral_counts(c)["global_layers"]
    active=2*layers*c.kv_heads*c.global_rank*bytes_per_value*tokens*batch
    candidate=2*layers*c.kv_heads*c.head_dim*bytes_per_value*tokens*batch
    previous=2*layers*c.kv_heads*96*bytes_per_value*tokens*batch
    return {"active_global_kv_bytes":active,"candidate_global_kv_bytes":candidate,
            "v17_96wide_global_kv_bytes":previous,"reduction_vs_v17":1-active/previous,
            "tokens":tokens,"batch":batch,"bytes_per_value":bytes_per_value}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--vocab-size",type=int,default=248320)
    p.add_argument("--global-rank",type=int,default=48)
    p.add_argument("--no-rope",action="store_true")
    p.add_argument("--fixed-support",action="store_true")
    a=p.parse_args()
    c=make_spec(a.vocab_size,global_rank=a.global_rank,rope=not a.no_rope,learned_support=not a.fixed_support)
    n=spectral_counts(c)
    print(json.dumps({"architecture":asdict(c),"counts":n,"parameter_reduction":1-n["trainable_parameters"]/TEACHER_PARAMETERS,
                      "global_kv_bf16_context_4096":cache_geometry(c,tokens=4096)},indent=2))


if __name__=="__main__":main()
