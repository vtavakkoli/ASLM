# ASLM — Adaptive Spectral Language Model

[![Research](https://img.shields.io/badge/status-research%20prototype-8b5cf6)](https://github.com/vtavakkoli/ASLM)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4%2B-EE4C2C)](https://pytorch.org/)
[![Triton](https://img.shields.io/badge/Triton-optional-76b900)](https://triton-lang.org/)
[![CPU tests](https://github.com/vtavakkoli/ASLM/actions/workflows/ci.yml/badge.svg)](https://github.com/vtavakkoli/ASLM/actions/workflows/ci.yml)

**A standalone causal language-model research platform for block-adaptive spectral computation, error-controlled inference and verified multi-token decoding.**

ASLM investigates whether useful neural representations can be learned and computed in a sparse spectral domain, rather than only compressing a conventional dense model for storage. It is an independent model architecture; Qwen, DFlash and other pretrained targets are not required.

## Versions

| Version | Configuration | Implemented experimental mechanism |
|---|---|---|
| 0.1 | dense | Dense causal Transformer, tied embeddings, RMSNorm, SwiGLU, append-only attention KV cache |
| 0.2 | spectral | Per-tile DCT and individual top-K coefficients; fixed support; trainable values |
| 0.3 | adaptive | Trainable support scores and straight-through hard top-K masks |
| 0.4 | native | Persistent spectral hidden states, coefficient-domain normalization/nonlinearity/attention |
| 0.5 | progressive | Nested coefficient tiers; input-dependent local error bound selects the smallest eligible tier |
| 0.6 | backend | Direct packed-int8 Triton sparse multiplication; COO and CSR reference backends |
| 0.7 | width | Teacher-forced multi-token heads, parallel block verification and cache cropping |

V0.6 and V0.7 are execution options over the trained architecture, not separate pretrained checkpoints. All variants train from scratch with the same corpus and objective; optional auxiliary prediction can be disabled with `--mtp-weight 0`.

## Architecture

```mermaid
flowchart TD
    A["Token + position embedding"] --> B["Block DCT"]
    B --> C["Persistent spectral hidden state"]
    C --> D["Adaptive spectral Q/K/V + causal attention"]
    D --> E["Spectral FFN + residual"]
    E --> F{"More layers?"}
    F -->|yes| C
    F -->|no| G["Inverse DCT + tied vocabulary head"]
    G --> H["Greedy anchor + future-token heads"]
    H --> I["Parallel target verification"]
    I --> J["Keep accepted prefix and crop KV cache"]
```

For each tile, let C be the orthonormal DCT-II matrix and S = C W Cᵀ. A spatial layer approximates W x by Cᵀ Sₖ C x; native spectral blocks operate directly on coefficients. The adaptive model retains the highest learned support scores per tile, not a shared low-frequency rectangle.

For a packed tier k, define Eᵢⱼ as the omitted coefficients relative to the stored maximum tier. In exact arithmetic, the layer-local residual obeys

    ||Δy||₂ ≤ sqrt( sum_i (sum_j ||E_ij||_F ||z_j||₂)^2 ).

This bound selects a tier independently for each input row. It does **not** certify end-to-end logit error or agreement with the dense reference. FP32 rounding is not included in the analytical bound. The native nonlinear model is a distinct architecture, not a coordinate-equivalent conventional model.

### Execution and comparisons

- Training: dense spectral GEMM with hard masked coefficients and surrogate support gradients. Fixed support and adaptive training are separate.
- Inference: freeze support, quantize retained values with one int8 scale per tile (or preserve FP32 with `--no-quantize`), compute in the spectral domain. No spatial dense weight reconstruction.
- Triton: direct packed sparse row computation, int8 loads and FP32 accumulation; experimental, not yet hardware-tuned. COO/CSR may expand values for reference computation. Runtime cache bytes are reported separately.
- Evaluation: same hashed document split, fixed held-out token windows, next-token perplexity and accuracy, kernel timings/error, per-prompt generated IDs, acceptance, target calls, throughput, cache bytes and peak CUDA allocated memory. Greedy/speculative outputs must match within each frozen model; cross-model quality is evaluated separately.

## Quick start on Linux

```bash
git clone https://github.com/vtavakkoli/ASLM.git
cd ASLM
# Use an existing CUDA-enabled Python environment, or install PyTorch appropriate for your GPU.
python -m pip install -e .
python -m unittest discover -s tests -v
```

### 1. Smoke test (all idle, visible GPUs)

```bash
python -m aslm.data --synthetic --output data/smoke \
  --train-tokens 50000 --val-tokens 5000 --test-tokens 5000
mkdir -p logs
nohup python -u scripts/launch.py --mode smoke --gpus auto \
  --data data/smoke --output-dir logs/smoke \
  > logs/smoke-launch.log 2>&1 &
tail -f logs/smoke-launch.log
```

This tests all five trainable configurations, with 50 training steps each, 50 held-out windows, five decoding prompts, and separate full/progressive evaluation. Synthetic data is a plumbing test, not a quality benchmark. The launcher skips busy devices while waiting, respects visible GPU indices/UUIDs, and never kills existing workloads. Cooperative GPU locks apply only to ASLM launchers; use the scheduler/allocated GPUs on shared systems.

```bash
python scripts/summarize.py logs/smoke
tail -f logs/smoke/*-train.log
```

### 2. Real corpus experiment

```bash
python -m pip install '.[data]'
python -m aslm.data --dataset roneneldan/TinyStories --output data/tinystories \
  --train-tokens 5000000 --val-tokens 100000 --test-tokens 100000
nohup python -u scripts/launch.py --mode full --gpus auto \
  --data data/tinystories --seeds 42 43 44 --preset small \
  --steps 5000 --context 256 --output-dir logs/tinystories-full \
  > logs/tinystories-launch.log 2>&1 &
```

Default tokenizer is UTF-8 bytes (258 vocabulary entries), chosen for independent reproducible experiments. `--tokenizer` optionally selects an existing Hugging Face tokenizer. The input corpus is split by document hash (90/5/5), exact duplicates are removed; this is not the official TinyStories split. For external validation, prepare a separate evaluation protocol. Train and evaluation token windows are seeded; sampled held-out windows may overlap. The corpus may be smaller than the requested budget if the source is exhausted.

### 3. Isolate spectral and decoding effects

```bash
# GPU 0 is relative to the process's CUDA visibility.
python -m aslm.evaluate --checkpoint logs/smoke/progressive-42.pt \
  --data data/smoke --device cuda:0 --backend triton --epsilon 0.1 \
  --width 4 --tokens 32 --windows 50 --prompts 50 \
  --output logs/progressive-triton.json
```

Use a fresh filename for each `--backend coo|csr|triton`, `--epsilon`, `--width` or `--no-quantize` ablation. Omit epsilon to use all retained coefficients. Set width 1 for greedy-only measurement. The kernel profiler also compares supported backends against a dense spectral layer.

### 4. Collect and download results

```bash
python scripts/summarize.py logs/smoke
ZIP="logs/ASLM-Results-$(date +%Y%m%d-%H%M%S).zip"
python scripts/export_results.py logs/smoke --output "$ZIP"
echo "$ZIP"
```

The export includes allowlisted numerical metrics, per-prompt exactness and token counts,
job status, and structured progress logs. It excludes checkpoints, datasets, raw
generated token IDs, command lines, absolute paths, hardware identifiers,
free-form errors, and raw logs. Review the archive before sharing externally.
For failed experiments, review any traceback locally before sharing it separately.

To download, use your own SSH alias and repository location on the compute host:

```bash
scp 'YOUR_SSH_ALIAS:YOUR_REPOSITORY_PATH/logs/ASLM-Results-YYYYMMDD-HHMMSS.zip' .
```

Do not commit private credentials, machine names, local paths, raw logs or archives.

## Scientific acceptance criteria

1. **Correctness:** causal cache tests, hard support sparsity, local bound tests and kernel numerical agreement.
2. **Quality:** matched token budget and seeds; held-out perplexity/accuracy before and after packing; compare native and progressive variants against dense.
3. **Efficiency:** separate encoded bytes, expanded execution caches, packed kernel latency and complete decode throughput. Compare actual generation length and quality, not parameter count alone.
4. **Speculation:** independently compare every generated token against greedy on the same frozen checkpoint and backend. Any mismatch disqualifies the speedup claim; shape-dependent rounding can cause failures.
5. **Confirmation:** multiple independent seeds, a larger corpus and context lengths, and controlled hardware profiling after the smoke test.

**Status:** implementation is an experimental research baseline, not a trained or validated large language model. No measured model quality, 2× speedup, or novelty claim is made. DCT, sparsity, progressive approximation and speculative generation have related prior work; the research hypothesis is their integration into native, locally error-controlled spectral computation.


