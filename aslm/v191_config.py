"""Numerical and architectural budget for the V0.19.1 native spectral student."""
import argparse
from dataclasses import asdict
import json
from .v19_config import TEACHER, REVISION, TEACHER_PARAMETERS
from .v191_model import make_spec, counts


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--global-rank",type=int,default=64)
    a=p.parse_args()
    c=make_spec(global_rank=a.global_rank);n=counts(c)
    params=n["trainable_parameters"]
    print(json.dumps({"teacher":TEACHER,"revision":REVISION,"teacher_text_parameters":TEACHER_PARAMETERS,
        "architecture":asdict(c),"counts":n,"reduction":1-params/TEACHER_PARAMETERS,
        "BF16_parameter_bytes":2*params,"FP32_Adam_training_arrays_bytes":16*params,
        "arithmetic":"FP32 residual, recurrent state, gate, RoPE and attention; BF16 major projections"},indent=2))


if __name__=="__main__":main()
