"""Native ASLM-376M parameter budget (no GPU or teacher weights required)."""
from dataclasses import dataclass, asdict, replace
import argparse
import json
from .v12_config import counts

TEACHER = "Qwen/Qwen3.5-2B"
REVISION = "15852e8c16360a2fea060d615a32b45270f8a8fc"
TEACHER_PARAMETERS = 1_881_825_088
BUDGET = TEACHER_PARAMETERS // 5
TRANSFORMERS = "5.16.1"


@dataclass(frozen=True)
class StudentSpec:
    vocab_size: int = 248320
    dim: int = 1536
    layers: int = 24
    heads: int = 16
    kv_heads: int = 4
    head_dim: int = 96
    ff: int = 4288
    delta_rank: int = 64
    embedding_rank: int = 256
    attention_every: int = 4
    chunk: int = 32
    k: int = 32
    native_intermediates: bool = True
    direct_init: bool = True
    spectral: bool = True
    rope_theta: float = 10000.


def student_counts(c):
    result = counts(c)
    new_embedding = c.vocab_size * c.embedding_rank + c.embedding_rank * c.dim
    result["trainable_parameters"] += new_embedding - result["embeddings"]
    result["embeddings"] = new_embedding
    return result


def make_spec(vocab_size=248320, tiny=False):
    if tiny:
        return StudentSpec(vocab_size=vocab_size, dim=64, layers=4, heads=4,
                           kv_heads=2, head_dim=16, ff=128, delta_rank=8,
                           embedding_rank=16, attention_every=2, chunk=8)
    base = StudentSpec(vocab_size=vocab_size, ff=64)
    if student_counts(base)["trainable_parameters"] > BUDGET:
        raise ValueError("Vocabulary too large for 376M budget")
    # Largest hardware-aligned FFN that fits the hard model-wide budget.
    per64 = student_counts(replace(base, ff=128))["trainable_parameters"] - student_counts(base)["trainable_parameters"]
    ff = 64 * (1 + (BUDGET - student_counts(base)["trainable_parameters"]) // per64)
    return replace(base, ff=ff)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--vocab-size", type=int, default=248320)
    a = p.parse_args()
    c = make_spec(a.vocab_size)
    n = student_counts(c)
    print(json.dumps({"architecture": asdict(c), "counts": n, "teacher_parameters": TEACHER_PARAMETERS,
                      "parameter_reduction": 1 - n["trainable_parameters"] / TEACHER_PARAMETERS,
                      "budget": BUDGET}, indent=2))


if __name__ == "__main__":
    main()
