# ASLM — Adaptive Spectral Language Model

[![Version](https://img.shields.io/badge/version-0.19.3-7c3aed)](#v0193--adaptive-colab-gpu-training)
[![V0.19.3 adaptive precision checks](https://github.com/vtavakkoli/ASLM/actions/workflows/v193-smoke.yml/badge.svg)](https://github.com/vtavakkoli/ASLM/actions/workflows/v193-smoke.yml)
[![V0.19.2 optimizer checks](https://github.com/vtavakkoli/ASLM/actions/workflows/v192-smoke.yml/badge.svg)](https://github.com/vtavakkoli/ASLM/actions/workflows/v192-smoke.yml)
[![V0.19.1 numerical checks](https://github.com/vtavakkoli/ASLM/actions/workflows/v191-smoke.yml/badge.svg)](https://github.com/vtavakkoli/ASLM/actions/workflows/v191-smoke.yml)
[![V0.19 numerical checks](https://github.com/vtavakkoli/ASLM/actions/workflows/v19-smoke.yml/badge.svg)](https://github.com/vtavakkoli/ASLM/actions/workflows/v19-smoke.yml)
[![V0.18 numerical checks](https://github.com/vtavakkoli/ASLM/actions/workflows/v18-smoke.yml/badge.svg)](https://github.com/vtavakkoli/ASLM/actions/workflows/v18-smoke.yml)
[![V0.17 numerical checks](https://github.com/vtavakkoli/ASLM/actions/workflows/v17-smoke.yml/badge.svg)](https://github.com/vtavakkoli/ASLM/actions/workflows/v17-smoke.yml)
[![ASLM-376M target](https://img.shields.io/badge/native%20student-376M-0ea5e9)](#v017--aslm-376m-native-student)
[![V0.16 recovery checks](https://github.com/vtavakkoli/ASLM/actions/workflows/v16-smoke.yml/badge.svg)](https://github.com/vtavakkoli/ASLM/actions/workflows/v16-smoke.yml)
[![V0.15 operator checks](https://github.com/vtavakkoli/ASLM/actions/workflows/v15-smoke.yml/badge.svg)](https://github.com/vtavakkoli/ASLM/actions/workflows/v15-smoke.yml)
[![V0.14 operator checks](https://github.com/vtavakkoli/ASLM/actions/workflows/v14-smoke.yml/badge.svg)](https://github.com/vtavakkoli/ASLM/actions/workflows/v14-smoke.yml)
[![V0.13 quality checks](https://github.com/vtavakkoli/ASLM/actions/workflows/v13-smoke.yml/badge.svg)](https://github.com/vtavakkoli/ASLM/actions/workflows/v13-smoke.yml)
[![V0.12 native training](https://github.com/vtavakkoli/ASLM/actions/workflows/v12-smoke.yml/badge.svg)](https://github.com/vtavakkoli/ASLM/actions/workflows/v12-smoke.yml)
[![V0.11 validation](https://github.com/vtavakkoli/ASLM/actions/workflows/v11-smoke.yml/badge.svg)](https://github.com/vtavakkoli/ASLM/actions/workflows/v11-smoke.yml)
[![V0.10 validation](https://github.com/vtavakkoli/ASLM/actions/workflows/v10-smoke.yml/badge.svg)](https://github.com/vtavakkoli/ASLM/actions/workflows/v10-smoke.yml)
[![V0.9 integration](https://github.com/vtavakkoli/ASLM/actions/workflows/v09-smoke.yml/badge.svg)](https://github.com/vtavakkoli/ASLM/actions/workflows/v09-smoke.yml)
[![Research](https://img.shields.io/badge/status-research%20prototype-8b5cf6)](https://github.com/vtavakkoli/ASLM)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4%2B-EE4C2C)](https://pytorch.org/)
[![Triton](https://img.shields.io/badge/Triton-optional-76b900)](https://triton-lang.org/)
[![CPU tests](https://github.com/vtavakkoli/ASLM/actions/workflows/ci.yml/badge.svg)](https://github.com/vtavakkoli/ASLM/actions/workflows/ci.yml)

**A standalone causal language-model research platform for block-adaptive spectral computation, error-controlled inference and verified multi-token decoding.**

ASLM investigates whether useful neural representations can be learned and computed in a sparse spectral domain, rather than only compressing a conventional dense model for storage. It is an independent model architecture; Qwen, DFlash and other pretrained targets are not required.

## V0.19.3 — Adaptive Colab GPU training

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/vtavakkoli/ASLM/blob/main/notebooks/ASLM_V193_Adaptive_GPU_Colab.ipynb)

No native-BF16-only assertion. `--precision auto` probes actual CUDA matmul support, selects native BF16 or falls back to FP16, and records the GPU model, capability, free memory and dtype in `hardware.json`. FP16 training uses explicit loss scaling and retries nonfinite gradients without applying an update. All 32 spectral decoder blocks and the 1.785B architecture are preserved. Below 21 GiB or with limited free device memory, the teacher may be dispatched across CPU/GPU; below 18 GiB, auto uses CPU gradient and moment offload. Offloaded teacher timing is reported separately and never qualifies for a resident GPU speedup claim. These paths require ample available host RAM and may be slow. The three-update full-model smoke and FP32/selected-precision cache audit remain required; hardware feasibility and quality must be measured, not inferred from memory estimates.

## V0.19.2 — 24GB GPU training

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/vtavakkoli/ASLM/blob/main/notebooks/ASLM_V192_24GB_Colab.ipynb)

Same **1,785,208,704 parameters, all 32 spectral decoder blocks** as V0.19.1. On a native-BF16 GPU with at least 21 GiB visible memory, train with `--optimizer auto`: use full AdamW at >=38 GiB, blockwise bitsandbytes AdamW8bit on smaller GPUs, or CPU-offloaded FP32 AdamW if bitsandbytes cannot be imported. The notebook retries a failed memory smoke with CPU offload in a fresh process, preserving the teacher cache rather than resuming partially updated weights.

Approximate training-array residency (parameters + gradients + optimizer moments, before activations, casts, workspaces and allocator overhead):

| Optimizer | GPU GiB | CPU moment GiB |
|---|---:|---:|
| FP32 AdamW | 26.60 | 0 |
| Blockwise AdamW8bit | 16.63 | 0 |
| CPU-offloaded FP32 AdamW | 13.30 | 13.30 |

FP32 trainable weights and gradients remain intact, BF16 autocast is used for major matrix products, activation checkpointing is enabled, and low-memory modes disable the autocast weight cache. Peak allocated/reserved GPU memory is recorded. CPU offload is a slower fallback. These are estimates, not measured 24GB GPU feasibility; full-size GPU smoke must pass at the requested context and accumulation. Numerical tolerances and architecture remain unchanged.

```bash
python -m pip install -e '.[v19,int8]'
python -m nltk.downloader punkt_tab punkt
python scripts/launch_v19.py --workers 1 --output logs/v192-24gb -- --architecture v191 --optimizer auto --full-geometry-smoke --tokens 10000000 --train-windows 8192 --context 256 --keep 64 --accumulation 4 --max-train-minutes 120
```

For Colab, use the notebook above (automatic CPU-offload smoke retry and ZIP export). If a terminal smoke fails due to optimizer memory, choose a fresh output directory with `--optimizer cpu-offload`. Do not bypass the actual cache correctness gate.

## V0.19.1 — All-Spectral A100

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/vtavakkoli/ASLM/blob/main/notebooks/ASLM_V191_A100_Colab.ipynb)

**32 native spectral decoder blocks:** 24 Delta-Spectral and 8 Global-Spectral, preserving the 9B teacher depth and the V19 student geometry (3,072 hidden, 8,576 FFN). The beta/decay gates now also operate on compact frequency support. The analytical parameter count is **1,785,208,704**, about **80.06% fewer** than the pinned text-only teacher. The tied factorized vocabulary remains separate from the decoder. Global output banks are spectral coefficients; no full spatial projection is reconstructed.

The V19 A100 smoke failed numerical cache verification (2/10). V19.1 addresses precision drift with FP32 residual/state, beta/decay gates, RoPE and attention, and BF16 major projections. The audit compares full-prefix and incremental logits at both FP32 and mixed BF16, retains the original RMS limits (0.003/0.025), traces the first failed position across every block/mixer, and checks chunk continuations. **The fix is experimental until the A100 gate passes.** It does not assert teacher-token equivalence.

Teacher initialization transfers a common embedding subspace into a tied PCA/DCT lift, and initializes every corresponding FFN via energy-selected teacher channels and block-DCT coefficients. Mixer parameters remain native random because their geometry differs. Spectral head support is annealed during the representation stage; checkpoint selection evaluates deployed hard support. A 10M-exposure distillation starts only after the actual full-size smoke passes. The Colab 120-minute optimizer cap is optional and may stop early; set TRAIN_MINUTES=0 to attempt the full exposure budget.

Single A100 40/80GB or H100, high-RAM Colab, sufficient disk for teacher, initialization and one student checkpoint. The notebook automatically exports JSON/log ZIPs on completion or caught failure. Example for an allocated A100 on a terminal:

```bash
python -m pip install -e '.[v19]'
python -m nltk.downloader punkt_tab punkt
python scripts/launch_v19.py --workers 1 --output logs/v191-a100 -- --architecture v191 --tokens 10000000 --train-windows 8192 --context 256 --keep 64 --accumulation 4 --max-train-minutes 120
```

The six matched Fast50 subsets, held-out perplexity, generated text, and GPU throughput are measured after the smoke. No accuracy or acceleration claim is made before those tests pass.

## Previous: ASLM-1.787B — native student of Qwen3.5-9B

**V0.19** scales global Delta-Spectral to 32 blocks, 3,072 hidden dimensions and a 768-dimensional factorized vocabulary. The pinned Qwen3.5-9B **text-only** causal LM has 8,953,803,264 parameters; the native student has 1,786,978,176 (80.042% fewer). The model is designed for larger-quality experiments with parallel teacher target extraction and sharded FSDP2 distillation. GPU training and quality are not yet established.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/vtavakkoli/ASLM/blob/main/notebooks/ASLM_V19_9B_Colab.ipynb)

V0.18 remains available: [375M global spectral Colab](https://colab.research.google.com/github/vtavakkoli/ASLM/blob/main/notebooks/ASLM_V18_Global_Spectral_Colab.ipynb).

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
| 0.8 | [distilled](#v08--activation-aware-distilled-spectral-models) | Pretrained conversion, activation-aware budgets and direct packed tiles |
| 0.9 | [hardware-aware](#v09--hardware-aware-spectral-language-model) | Structured columns, fused CUDA kernels, progressive tiers and native training |
| 0.10 | [native spectral](#v010--native-spectral-language-model) | Learned support, compact GEMMs, native token-budget training, parameter-matched controls and CPU/CUDA comparison |
| 0.11 | [Delta–Spectral Hybrid](#v011--delta-spectral-hybrid-and-execution-optimization) | Native recurrent delta memory, periodic attention, AVX-512/Triton selected-frequency execution, real INT8 controls |
| 0.15 | [Activation-aware spectral replacement](#v015--activation-aware-spectral-replacement) | Learned generalized block bases, compact BF16 FFNs, per-layer distillation, fused split-K GEMV, independent Fast50/Fast500 |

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



## Pretrained experiment — ASLM-SmolLM2-135M

An independent transfer experiment converts the existing Apache-2.0
[SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct)
checkpoint (approximately 134.5M parameters) into ASLM spectral projections. It
keeps the original tokenizer, embeddings, RoPE, attention, layer norms, KV cache,
nonlinearities and output head. This is post-training conversion, not the native
persistent-state V0.4 architecture, and not a newly pretrained model.

Each selected Llama-style projection is split into 8×8 tiles, transformed by the
orthonormal DCT, and retains its own top-K coefficient magnitudes. The default
packs retained coefficients as INT8. The spatial activation is transformed on
input and output of each projection; multiplication takes place in spectral
coordinates. The original spatial weight is not reconstructed. Full-rank
unquantized spectral GEMM is a numerical control. The `gemm` backend expands
a dense spectral matrix for a diagnostic comparison; the `triton` backend
executes packed sparse coefficients directly. Expanded caches count toward
runtime memory. The hybrid option uses dense spectral GEMM only for multi-row
prefill and packed decode. Native nonlinear replacement and support learning
would require separate training and are not claimed here.

### FastEval-50 profiles

| Profile | Projection scope | Coefficients per 8×8 tile | Execution |
|---|---|---:|---|
| full64 | All | 64 | FP32 spectral GEMM control |
| mlp48 | MLP | 48 | INT8 auto |
| mlp32 | MLP | 32 | INT8 auto |
| all48 | Attention + MLP | 48 | INT8 auto |
| all32 | Attention + MLP | 32 | INT8 auto |
| all16 | Attention + MLP | 16 | INT8 auto |
| mlp32-gemm | MLP | 32 | INT8 expanded spectral GEMM |
| mlp32-hybrid | MLP | 32 | INT8 packed decode + spectral GEMM prefill |

Each profile runs a matched dense baseline on the same device before
conversion. The 50 short-answer questions use the previous lab's deterministic
five categories (arithmetic, reasoning, knowledge, extraction, code).
Strict normalized answer correctness, per-case regressions, answer-token NLL
and accuracy, exact generated-token agreement, generation throughput, latency,
retained energy, packed storage and expanded execution memory are measured
separately. A short-answer score is not a comprehensive language-model
benchmark. Different output lengths can affect throughput, so latency is
reported separately. No speculative verification is used here: unlike
speculation, lossy projection conversion may change target outputs.

```bash
python -m pip install -e . "transformers>=4.45"
mkdir -p logs
nohup python -u scripts/launch_smol.py --gpus auto --limit 50 \
  --tokens 24 --output-dir logs/smol135m-fast50 --save-models \
  > logs/smol135m-launch.log 2>&1 &
```

The scheduler runs one profile per idle allocated GPU, using existing CUDA
visibility and cooperative locks. `--save-models` is optional and saves
converted weights, recipe, configuration and tokenizer, not expanded caches.
Use unique output folders for subsequent runs.

```bash
python scripts/summarize_smol.py logs/smol135m-fast50
tail -f logs/smol135m-fast50/*.log
```

To test just one profile on a specific allocated device:

```bash
python -u -m aslm.smol_benchmark --device cuda:0 --scope mlp --k 48 \
  --backend auto --limit 50 --tokens 24 \
  --output logs/smol-mlp48.json --save-model checkpoints/smol-mlp48
```

To load a saved custom checkpoint:

```python
from aslm.smol import load_packed
model, tokenizer = load_packed("checkpoints/smol-mlp48", device="cuda:0", backend="auto")
```

The custom checkpoint uses ASLM's loader, not standard
`AutoModelForCausalLM.from_pretrained`. Keep checkpoint directories private
unless prepared for distribution with the original model license and notices.

To share results without private raw logs, paths or model weights:

```bash
ZIP="logs/ASLM-Smol135M-Fast50-$(date +%Y%m%d-%H%M%S).zip"
zip -j "$ZIP" logs/smol135m-fast50/*.json
echo "$ZIP"
```

The benchmark JSON contains numerical experiment fields only (no prompt or
generated text/token IDs). Review any raw error logs locally before sharing.

**Companion multiple-choice evaluation:** the initial pretrained CPU experiment
showed a strict-answer floor effect (both models scored 0/50). Each GPU profile
therefore also runs a four-choice version of the same 50 questions with
balanced correct-letter positions and conditional likelihood scoring, independent
of generated answer formatting. Report both protocols; four-choice accuracy is
not the same metric as free-form generation accuracy. Chance accuracy is 25%.

## V0.8 — Activation-aware distilled spectral models

The first pretrained GPU experiment showed exact full-rank conversion but
quality degradation after pruning and expensive expanded execution caches.
V0.8 adds a separate research pipeline, without changing V0.7 checkpoints.

| Version | Implemented component |
|---|---|
| 0.8.0 | High-retention K56 and K60 magnitude controls |
| 0.8.1 | Teacher activation second-moment calibration and weighted top-K |
| 0.8.2 | Layer-specific discrete coefficient budgets under a global coefficient count |
| 0.8.3 | QAT-style retained-coefficient training using logit KL, next-token CE and normalized intermediate hidden-state MSE |
| 0.8.4 | Direct local packed tile Triton kernel; byte-sized local indices and local row offsets, no expanded CSR/COO index cache |
| 0.8.5 | Persistent orthonormal spectral residual stream for Llama-style models, with spectral-coordinate RMSNorm |
| 0.8.6 | WikiText-2 held-out perplexity, FastEval-50 content-choice, ARC-Easy and HellaSwag likelihood scoring |
| 0.8.7 | Equal-length cached decode comparison and independent dense BF16 / bitsandbytes INT8 controls |

### Scientific details

For a tile coefficient S[i,j] the score is S[i,j]^2 E[z[j]^2], where
z is the block-DCT of the actual teacher input. This is a diagonal covariance
approximation, not a global error certificate. The adaptive planner allocates
discrete increments to maximize a normalized local proxy per additional
coefficient under the specified global count. It is not guaranteed globally
optimal and the actual weighted mean K can be less than the requested budget.

Distillation updates only the selected coefficients; all unconverted weights
stay frozen. The objective is temperature-scaled teacher KL plus CE and
normalized hidden-state MSE. Simulated INT8 quantization uses a straight-through
rounding estimator. Training uses differentiable **dense spectral GEMM**, not
the frozen sparse kernel. Reported retained-energy statistics refer to the
initial selected teacher support (before distillation).

The persistent mode keeps the embedding/residual stream in DCT coordinates
between decoder layers, applies RMSNorm's learned spatial diagonal as small
spectral tile matrices, and converts Q/K/V and MLP gate/up outputs into spatial
coordinates for the unchanged RoPE, attention and nonlinearities. Attention
outputs and MLP down projections return directly to spectral residual
coordinates. Final normalization returns to spatial coordinates for the tied
vocabulary head. This adapter requires `input_ids`, Llama-style layers and
`--scope all`; it is not a new natively pretrained architecture.

The direct tile kernel reads the local packed representation; unlike the
previous row/column backend, it does not allocate expanded persistent weight
indices or reconstructed weights. It is experimental and may still be slower
than GEMM, especially at high retention. `--backend gemm` is a diagnostic
control that materializes a dense **spectral** matrix. `--backend auto` selects
tile on CUDA with Triton, GEMM otherwise; the actual backend and expanded cache
bytes are reported. No GPU speedup is claimed before measurement.

### Run V0.8 experiments on allocated GPUs

```bash
python -m pip install -e '.[data,int8]'
mkdir -p logs
nohup python -u scripts/launch_v08.py --gpus auto --suite all \
  --limit 50 --calibration 16 --steps 50 --context 128 \
  --windows 50 --prompts 5 --tokens 64 --repeats 2 \
  --output-dir logs/aslm-v08-full > logs/aslm-v08-launch.log 2>&1 &
```

This launches eleven independent profiles, one per idle visible allocated GPU:
K56/K60 magnitude controls, activation-aware K56, adaptive K56, distilled K56,
distilled adaptive K56, persistent full-rank control, persistent distilled K56,
GEMM control, BF16 dense reference, and bitsandbytes INT8 dense reference.
The INT8 reference requires CUDA, bitsandbytes and accelerate; an unavailable
backend fails visibly rather than masquerading as INT8. `--profiles` selects a
subset, and `--save-models` stores packed checkpoints excluding the controls.
For a quick first pass use `--suite fast50 --steps 20 --windows 10`.

```bash
python scripts/summarize_v08.py logs/aslm-v08-full
tail -f logs/aslm-v08-full/*.log
```

Data: WikiText-2 train provides nonoverlapping calibration then distillation
windows, while test supplies held-out perplexity and decode prompts.
ARC-Easy test and HellaSwag validation use seeded 50-example samples;
candidate continuation likelihoods are length-normalized and raw likelihood
accuracy is also reported. FastEval-50 now additionally uses actual answer
content rather than a letter prompt. These are research samples, not official
full-benchmark lm-evaluation-harness scores. Dataset downloads require access
to Hugging Face; `--corpus synthetic` is a smoke-test fixture, not evidence of
real language modeling quality. Equal-length decode fixes the number of new
tokens, warms up both paths and synchronizes CUDA for timed repeats. Peak
allocated GPU memory is measured with the teacher removed for student decode.
Independent BF16/INT8 controls use identical prompts, seed, and length; tensor
bytes count registered tensors, not all auxiliary third-party quantization
state. Compare independent profiles cautiously because GPU load can differ.

After choosing a candidate using fold 0, rerun the chosen profile and precision
controls with `--eval-fold 1` and the same seed, context and sample sizes, which
uses disjoint windows and external-task samples. The fixed FastEval-50 content
questions are unchanged across folds. Training does not use either held-out
fold. Accuracy/regressions and likelihood drift must be reported separately
from throughput, and 50-question samples are not a statistical guarantee.

```bash
python -m aslm.v08_benchmark --device cuda:0 --scope all --k 56 \
  --adaptive --persistent --steps 50 --limit 50 --suite all \
  --output logs/v08-persistent.json --save-model checkpoints/v08-persistent
```

Reload with `from aslm.v08 import load08; model, tokenizer = load08("checkpoints/v08-persistent", device="cuda:0")`.
The custom checkpoint is not a standard AutoModel checkpoint. Keep the original
model license/notice when distributing weights.

Share numerical JSON only, without raw logs, local infrastructure identifiers or weights:

```bash
ZIP="logs/ASLM-V08-Results-$(date +%Y%m%d-%H%M%S).zip"
zip -j "$ZIP" logs/aslm-v08-full/*.json
echo "$ZIP"
```

## V0.9 — Hardware-Aware Spectral Language Model

V0.8 GPU observations on SmolLM2-135M-Instruct motivate regular coefficient
groups. The packed tile codec reduced memory but did not beat dense BF16.
V0.9 preserves the V0.8 pipeline and adds the following experimental tracks.

| Version | Implementation |
|---|---|
| 0.9.0 | Separate warm CUDA-event stage attribution and PyTorch CPU/CUDA kernel profiling; never mix instrumentation into published throughput |
| 0.9.1 | Matched dense projection distillation: identical corpus windows, optimizer, loss, token budget, seed and precision schedule |
| 0.9.2 | K16/24/32/40/48 arbitrary top-K and regular-column screen |
| 0.9.3 | Per-tile shared input-frequency columns; compact ordered byte indices and contiguous values for eight outputs |
| 0.9.4 | Direct CUDA/Triton INT8 or BF16 coefficient loads, fused dequantization, multiply-accumulate and optional inverse DCT; separate input DCT/cast |
| 0.9.5 | Activation-dependent nested coefficient tiers with a local omitted-column norm bound and same-checkpoint full-cap ablation |
| 0.9.6 | 500, 1000 and 5000 step schedules with matched dense controls |
| 0.9.7 | Randomly initialized native spectral residual model, paired with a dense random-init model trained on the same tokens; tiny/smol sizes |
| 0.9.8 | Frozen packed checkpoint reload, independently sampled fold, optional matched trained dense reference |

### Representation and progressive bound

For each 8x8 coefficient tile, choose c=K/8 input-frequency columns ranked by
their summed output-row spectral energy (optionally weighted by teacher
activation second moments). Each column contributes 8 coefficients. This
regularity is different from arbitrary individual top-K; it sacrifices some
selection flexibility for aligned loads and index sharing. The GPU kernel
reads one byte index per retained input-frequency column and either int8 or
BF16 coefficients. It does not construct an expanded sparse or dense weight
matrix. FP32 accumulators are used, not integer tensor cores. The native
kernel is experimental and may still underperform optimized dense GEMM. The
dense spectral reference backend expands/cache matrices and is a correctness
control, not evidence of compressed execution.

For a packed full-cap spectral operator S and a lower nested tier S_c, the
local exact-arithmetic bound is

```text
|| (S - S_c) z ||_2 <= sum_j || (S - S_c)[:,j] ||_2 * |z_j|
choose the smallest c with bound <= tolerance * ||z||_2 * ||S||_F
```

The norm vectors are computed from **packed** (dequantized) values, so the
comparison is with the same full-cap packed model, not the original dense
teacher. GPU routing stays on-device; the packed kernel loops only over
selected column chunks. This bound does not certify end-to-end generation
accuracy, finite-precision arithmetic, or error relative to the original
teacher. Dynamic routing and small reductions have overhead. The reference
backend intentionally computes every candidate tier rather than promising
speedup. Set `--profile-tokens 4` to collect tier utilization separately from
timed runs. Progressive jobs also measure the same packed checkpoint with
routing disabled, controlling for differences in training. Nested training
alternates full and reduced tiers while optimizing the existing support.

For native scratch, a Llama-style attention skeleton starts from random
initialization, with directly initialized spectral projection coefficients
and random column supports. Embedding, residual RMSNorm and tied output
weights are trained in spectral coordinates; attention/RoPE and MLP
nonlinearities remain spatial. This is native coordinate training, not a
pretrained conversion or a claim of pretrained-level quality after 5000
steps. A tiny native model is the default; `--scratch-size smol` uses the full
source-model shape (more expensive). Scratch pairs report actual trainable
parameter counts and equal token budget, not equal active parameter counts.
Dense and spectral distillation use the same named projections, but dense
has all their weights trainable. Low-precision optimizer parameters use
FP32 master weights; forward/gradient arithmetic can still differ by
precision/layout.

### GPU test and experiment campaigns

```bash
python -m pip install -e '.[data,gpu]'
python -m unittest discover -s tests -p test_v09.py -v
mkdir -p logs
nohup python -u scripts/launch_v09.py --gpus auto --campaign screen \
  --limit 50 --calibration 16 --context 128 --windows 50 --prompts 5 \
  --tokens 64 --repeats 2 --short-steps 500 --save-models \
  --output-dir logs/aslm-v09-screen > logs/aslm-v09-screen.log 2>&1 &
```

Use only GPUs allocated to the current job. Cooperative ASLM locks and
live GPU memory/utilization checks avoid scheduling on busy visible cards.
`--campaign smoke` uses two training steps by default; set
`--suite fast50 --limit 5 --windows 3 --context 32 --prompts 1 --tokens 8 --repeats 1`
for a compact end-to-end check. `--campaign screen` covers the sparsity sweep,
profiled precision variants, dense BF16 reference, progressive and persistent
variants, and shorter distillation controls. `--campaign all` additionally
runs every 500/1000/5000-step dense and spectral control, plus native scratch
pairs. The long experiments may take substantially longer than V0.8.
`--profiles` selects individual jobs; `--train-windows` optionally fixes the
number of unique training windows (cycled deterministically), otherwise
each schedule uses one disjoint training window per step. Calibration,
training and test windows are separate. A 5000-step run at context 128
requires 640,000 training input tokens plus calibration.

The launcher requires the CUDA backend for spectral runs and does not
silently substitute a reference backend. On a CPU, use the direct benchmark
with `--device cpu --backend reference`. The two precision profiling variants
use BF16 model activations and either INT8 or BF16 spectral weights; arbitrary
top-K uses FP32 spectral arithmetic as a V0.8 control. Other screening
profiles default to FP32 spectral activations for a matched comparison.
Timings, memory, prediction agreement, NLL, perplexity and regression counts
are recorded in numerical JSON; no generated text is exported.

```bash
watch -n 10 python scripts/summarize_v09.py logs/aslm-v09-screen
tail -f logs/aslm-v09-screen/*.log
```

### Confirm a selected candidate without retraining

Pick a model only after reviewing fold 0, and do not tune on the confirmation
fold. Use the same seed and evaluation sample sizes stored in its checkpoint.
External task samples and WikiText test windows are disjoint between folds;
the fixed FastEval-50 questions are necessarily repeated. Dense BF16 and
dense trained controls should be measured on the same allocated GPU.

```bash
python -u -m aslm.v09_benchmark --device cuda:0 \
  --confirm logs/aslm-v09-screen/distill32-short-model \
  --eval-fold 1 --profile-tokens 4 \
  --output logs/v09-confirm-original.json

python -u -m aslm.v09_benchmark --device cuda:0 \
  --confirm logs/aslm-v09-screen/distill32-short-model \
  --reference-checkpoint logs/aslm-v09-screen/dense-distill-short-model \
  --eval-fold 1 --output logs/v09-confirm-matched.json
```

For native scratch confirmation, `--reference-checkpoint` must point to the
paired `<native-profile>-model-dense` saved next to the native checkpoint.
Checkpoints are custom, reloadable via
`from aslm.v09 import load09; model, tokenizer, recipe, metadata = load09(folder, device)`.
The fixed support is stored together with packed codes and geometry;
no conversion from the source weights is needed after reload. Only distribute
weights with the applicable source-model license/notice. The CPU smoke
workflow uses synthetic data and short training solely to validate the
pipeline; it cannot establish a GPU speedup or real-task quality improvement.

Share numerical results only:

```bash
ZIP="logs/ASLM-V09-Results-$(date +%Y%m%d-%H%M%S).zip"
zip -j "$ZIP" logs/aslm-v09-screen/*.json
echo "$ZIP"
```


## V0.10 — Native Spectral Language Model

**Research objective:** train compact spectral parameters directly, instead of treating compression of a pretrained teacher as the primary objective. A compact representation alone does not establish lower latency or comparable quality.

| Track | Implemented experiment |
|---|---|
| 0.10.0 | Numerical audit of V0.9 fixed/dynamic CUDA budgets versus the packed reference, plus V0.10 FP32/BF16 frozen/tier checks; optional saved V0.9 model |
| 0.10.1 | From-scratch causal LM training on 5M and 10M predicted WikiText-103 tokens, with exact budget milestones |
| 0.10.2 | Learned ordered support via straight-through masked softmax; fixed-support ablation at the same coefficient budget |
| 0.10.3 | Dense baseline matched in total trainable parameters (within 1%) by adjusting FFN width; full-width dense baseline also retained |
| 0.10.4 | Compact regular GEMM using selected input-frequency columns and output transform folded into the compact weight; PyTorch CPU/CUDA libraries, no claimed custom tensor-core kernel |
| 0.10.5 | BF16 autocast with FP32 optimizer/master parameters; FP32 comparator |
| 0.10.6 | Six-feature learned request-level half/full budget controller, fit on validation only, with conservative calibration fallback and measured same-checkpoint ablation |
| 0.10.7 | Two training seeds, paired held-out language/task scores, identical checkpoint CPU/CUDA comparisons and numerical aggregate reports |

### Compact spectral operator

V0.9 selected different input columns within each output tile. V0.10 deliberately
shares an ordered input-frequency support across **all output rows of a
projection**. Each 8-input tile retains c = K/8 frequencies. A direct spectral
parameter matrix has shape m by (n c / 8); learned support adds only n scores.
Selection is hard in the forward pass with a surrogate gradient in training.
At evaluation time the support is frozen. For a spatial output the inverse
output basis is folded into the compact matrix, not expanded into an m by n
spatial weight. The resulting gather or small batched DCT and regular GEMM
run on CPU and CUDA. These GEMMs are tensor-core-friendly with BF16 and
aligned dimensions, but actual tensor-core dispatch and speed must be measured.
There is no new INT8 or fused custom tensor-core kernel in V0.10.

| Model family | Actual pretrained reference | Native model |
|---|---|---|
| Smol | HuggingFaceTB/SmolLM2-135M | Same Llama geometry/tokenizer, random initialization; spectral attention and FFN with native spectral residual coordinates, approximately 81M trainable parameters at K32 (actual count logged) |
| Qwen | Qwen/Qwen3.5-0.8B | Same text-only hybrid attention/recurrent backbone/tokenizer, random initialization; spectral MLPs only, no Llama-specific residual conversion |

Both pretrained controls use the actual weights, with an additional K32
MLP-only compact weight conversion; these are distinct from the native
random-init experiments. Qwen matching targets its own compact parameter
count, not 81M. Five to ten million tokens are exploratory pretraining budgets,
not a replication of either source model's original training.

### Run experiments

Use Python 3.10+ and a recent Transformers release that supports Qwen3.5
text-only CausalLM (Transformers 5.2 or newer; use the tested current release).
Install dependencies into the chosen environment:

```bash
python -m pip install -e '.[v10]'
# CUDA numerical audit additionally needs matching Triton and CUDA PyTorch.
```

Quick synthetic pipeline check on both architectures, with CPU and GPU
evaluation. This uses tiny random-init configurations, not the full models:

```bash
python -u scripts/launch_v10.py --campaign smoke --gpus auto \
  --models smol qwen --variants native-learned dense-matched \
  --eval-dtypes float32 bfloat16 --cpu-threads 8 \
  --output-dir logs/aslm-v10-smoke
```

For actual pretrained models (50 examples per suite, K32, same precision on
both devices):

```bash
python -u scripts/launch_v10.py --campaign pretrained --gpus auto \
  --models smol qwen --suite fast50 --limit 50 \
  --eval-dtypes float32 bfloat16 --cpu-threads 1 4 16 \
  --output-dir logs/aslm-v10-pretrained
```

Full native experiment, including 5M and 10M checkpoint milestones. Each model
has four variants and two seeds (16 independent training runs). Training uses
identical token budgets, data order, optimizer settings and precision within
each family. Checkpoints are frozen and evaluated separately on GPU and CPU:

```bash
python -u scripts/launch_v10.py --campaign full --gpus auto \
  --models smol qwen --seeds 42 43 --train-tokens 5000000 10000000 \
  --precision bfloat16 --eval-dtypes bfloat16 --cpu-threads 8 \
  --suite all --limit 50 --folds 1 \
  --output-dir logs/aslm-v10-full
```

GPU jobs use only visible, requested, idle cards and cooperative locks.
CPU timing jobs are serialized after GPU jobs to avoid competing benchmarks;
choose CPU thread counts appropriate to the allocation. Use
`--gpus none` for CPU-only runs, `--skip-cpu` for GPU-only runs,
`--include-pretrained` to append the pretrained controls, and
`--v09-checkpoint PATH` to audit actual prior packed V0.9 weights. The full
campaign stores both 5M and 10M FP32 checkpoints for every training run; plan
for tens of GB of disk and substantially more time than a smoke test.

The controller sees only prompt embeddings, predicts a half/full ceiling
once per request, and falls back to full budget if calibration fails.
Its quality tolerance is empirical validation NLL, not a proof of exact
greedy generation. The evaluation reports full-cap vs controlled accuracy,
held-out NLL/PPL, exact sequence agreement, tier use and measured speed
including controller and tier-cache changes.

```bash
watch -n 15 python scripts/summarize_v10.py logs/aslm-v10-full
python scripts/summarize_v10.py logs/aslm-v10-full \
  --output logs/aslm-v10-full/aggregate.json
```

Use a confirmation fold not used for model selection. WikiText held-out
windows, ARC-Easy and HellaSwag samples differ between folds (FastEval-50
is fixed). The summary pairs model family, training protocol, actual token
count, seed, evaluation inputs and precision. It reports per-device spectral
speedups vs both dense controls, CPU/GPU speed ratio for identical
checkpoints, task score and PPL differences, and mean/stdev across seeds.
CUDA allocated peak decode memory and CPU process high-water RSS have
different accounting boundaries and must not be interpreted as directly
comparable measures of memory.

```bash
# Numerical reports only; raw logs/checkpoints can contain local paths.
ZIP="logs/ASLM-V010-Results-$(date +%Y%m%d-%H%M%S).zip"
zip -j "$ZIP" logs/aslm-v10-full/*.json
echo "$ZIP"
```

CPU smoke tests validate numerical/parity and integration behavior only,
not full-corpus quality, CUDA correctness, or acceleration. All speed or
quality claims require the corresponding completed numerical reports.

### Verified CPU integration and initial real-model benchmark

[CPU validation](https://github.com/vtavakkoli/ASLM/actions/runs/52077537234)
passed all 870 CPU numerical checks, five V0.10 unit tests, and all 13
tiny native pipeline jobs. The
[actual-model FastEval-50 benchmark](https://github.com/vtavakkoli/ASLM/actions/runs/52077883993)
used the two original pretrained backbones, BF16, two CPU threads, 50 fixed
multiple-choice questions, eight held-out WikiText-103 windows, and three
32-token decode prompts with three timing repeats per prompt.

| Pretrained model | Dense decode (tok/s) | K32 compact decode (tok/s) | Speedup | Dense accuracy | Compact accuracy | Dense PPL | Compact PPL |
|---|---:|---:|---:|---:|---:|---:|---:|
| SmolLM2-135M | 39.17 | 40.70 | 1.039x | 50% | 24% | 54.13 | 2,870,853.50 |
| Qwen3.5-0.8B | 18.87 | 19.98 | 1.059x | 72% | 26% | 62.35 | 118,131.79 |

These are **untrained pretrained-weight conversions**, not native-trained
ASLM checkpoints. The modest CPU speedups do not compensate for the
severe quality loss. Model tensor storage fell by approximately 29.5%
and 17.5%, respectively. Neither result establishes a useful compressed
language model or a CPU-over-CUDA advantage. Full-size 5M/10M native
training and CUDA numerical/performance confirmation remain pending.


### Native V0.10 result (full-size, two seeds)

All 42 jobs completed, with 870/870 CPU and 1,374/1,374 CUDA packed-layer
checks passing. Each model trained from random initialization on the same
5M/10M WikiText-103 predicted tokens. The following are means of seeds
42 and 43 at the 10M milestone; A30, BF16, fold 1. CPU comparisons use
eight threads. These results are for the Smol-sized architecture only.

| Architecture | Trainable parameters | Held-out PPL | Three-task mean accuracy | GPU tok/s | CPU tok/s |
|---|---:|---:|---:|---:|---:|
| Dense full | 134.52M | 35.25 | 27.00% | 43.81 | 26.92 |
| Dense matched | 81.43M | 36.54 | 27.00% | 46.50 | 27.60 |
| Native fixed | 81.43M | 35.35 | 25.33% | 41.44 | 27.41 |
| Native learned | 81.58M | 43.11 | 23.67% | 41.44 | 27.38 |

At 5M tokens, fixed spectral PPL was 59.30 vs 63.65 matched and 62.01
full dense. Fixed spectral is the preferred checkpoint for optimization:
39.46% fewer trainable parameters than full dense, almost identical
held-out PPL, but a small task accuracy gap and no robust acceleration.
Its mean 10M training duration was 42.6 minutes vs 23.0 matched dense.
The learned budget controller correctly disabled reduced tiers in every
calibration job. Native training solves the previous conversion-induced
perplexity collapse, but the small data budget and single evaluation fold
do not establish general language quality equivalence.

## V0.11 — Delta-Spectral Hybrid and Execution Optimization

**Two independent experiments, not one confounded comparison.**

- **V0.11-Opt** reuses the already trained V0.10 fixed-spectral checkpoint,
  with the original frozen compact GEMM as reference. No retraining or
  frequency reselection is allowed in this experiment.
- **ASLM-Delta** is a new native causal LM with rank-reduced spectral delta
  memory in most blocks and periodic global causal attention. Its hybrid
  structure is inspired by the general linear-attention/softmax-attention
  design family; it is not a Qwen checkpoint or a reproduction of Qwen's
  implementation. Train it from random initialization.

```mermaid
flowchart TD
    A["Token embedding in spectral coordinates"] --> B["Spectral residual + RMS normalization"]
    B --> C{"Periodic global layer?"}
    C -->|No| D["Compact q, k, v spectral projections"]
    D --> E["Rank-r gated delta memory"]
    E --> F["Spectral output projection"]
    C -->|Yes| G["Compact spatial q, k, v + RoPE"]
    G --> H["Global causal grouped-query SDPA"]
    H --> F
    F --> I["Residual and compact spectral SwiGLU"]
    I --> J{"More blocks?"}
    J -->|Yes| B
    J -->|No| K["RMSNorm + tied vocabulary head"]
```

### Delta-state mathematics

For each recurrent head, retain a small FP32 state S of shape r by r.
The query and key are normalized in the native frequency coordinates.
For decay lambda and update gate beta in (0,1):

```text
S_pre = lambda_t S_(t-1)
e_t   = v_t - k_t^T S_pre
S_t   = S_pre + beta_t k_t e_t^T
y_t   = q_t^T S_t
```

Training solves an algebraically equivalent causal unit-lower-triangular
system in chunks (default 32) rather than launching a Python loop over
individual tokens. Decode uses a single state update, optionally one
fused Triton kernel per recurrent layer, and caches no historical K/V
for recurrent layers. Periodic global attention still has a growing KV
cache. ASLM-Delta's recurrent rank and fixed K support are configurable.
Fixed support is initialized once and the *retained coefficients* learn
directly. The selected-input transform is used during training as well,
without computing the discarded DCT frequencies. No dense spatial weight
is reconstructed. The same geometry has full and parameter-matched dense
hybrid controls, with fixed token budget, seed, optimizer and data.

### V0.11 execution roadmap

| Track | Implemented mechanism |
|---|---|
| 0.11.0 | Separate warm per-layer select/GEMM/total timing at 1, 32, 128 tokens |
| 0.11.1 | One selected-frequency DCT/gather operation, not a full DCT then selection |
| 0.11.2 | Runtime-dispatched C++ AVX-512 FP32 selected DCT/gather; BF16 storage/load and FP32 accumulation; portable scalar fallback |
| 0.11.3 | Matched FP32/BF16 CPU thread sweeps |
| 0.11.4 | Actual per-channel CPU dynamic INT8 and CUDA integer GEMM with per-row scales and dynamic activation quantization; dense controls quantize the same eligible projections |
| 0.11.5 | Triton selected DCT/gather + compact GEMM; experimental single-token fused projection; fused delta-state decode |
| 0.11.6 | Same-checkpoint pairwise quality/exactness gates, disjoint confirmation fold and two-seed speed confirmation |

The native CPU input kernel is serial within a projection; PyTorch GEMM
uses the selected thread count. AVX-512 is runtime detected, not assumed.
CPU BF16 is storage with FP32 transform accumulation, not a claim of
BF16 matrix instructions. Native CPU compilation requires a C++17
compiler (default g++). CUDA requires a compatible Triton and CUDA
PyTorch. Actual INT8 inference is performed by CPU quantized linear or
CUDA torch._int_mm, not a dequantized float GEMM; embeddings, output head
and non-projection layers remain in the requested dtype. The CPU
quantized pack is opaque: report logical quantized payload separately
from measured process RSS. CUDA INT8 pads activation dimensions when
required, and includes padding cost in measured throughput.

The fused CUDA projection is a single-token experimental kernel; prefill
uses selected DCT/gather plus compact GEMM. All throughput must be
measured—neither fused execution nor recurrent memory guarantees a
speedup. The numerical audit tests finite INT8 output, not exact INT8
equivalence. The independent speed gate requires two matched seeds and
a confirmation fold, per-seed acceleration, stable repeats, and quality
criteria: unquantized execution must match sampled greedy sequence hashes
and stay within 1% PPL and 1 percentage point task accuracy; INT8 permits
up to 5% PPL increase and 2 points accuracy loss (not exact generation).
These are explicitly predeclared research pilot tolerances.

### Run V0.11-Opt without retraining

Use a completed V0.10 native run containing native-fixed, dense-matched
and dense-full checkpoints at the chosen milestone.

```bash
python -u scripts/launch_v11.py --campaign optimize-screen \
  --source-run logs/aslm-v10-native \
  --gpus auto --cpu-threads 1 4 8 16 \
  --eval-dtypes float32 bfloat16 --output-dir logs/aslm-v11-screen
```

The screen profiles the fixed model and benchmarks matched dense controls
on identical samples; choose the CPU thread count, precision and candidate
backend based on screen results. For an independent confirmation with
two seeds, use fresh fold 2 (FastEval-50 itself is fixed):

```bash
python -u scripts/launch_v11.py --campaign optimize-confirm \
  --source-run logs/aslm-v10-native \
  --gpus auto --seeds 42 43 --cpu-threads 8 \
  --eval-dtypes bfloat16 --fold 2 --output-dir logs/aslm-v11-confirm
```

For a narrower confirmation, set --cpu-backends and --gpu-backends
to reference plus the selected candidate, using the precision and thread
count fixed from screening. Include reference and int8 on both devices
for a matched quantization comparison. All GPU workers use visible,
requested and idle device locks; CPU evaluation is serial by default.

### V0.11.1 NUMA-aware CPU screening

For initial screening on a multi-socket Linux server, add `--cpu-workers 16`.
The scheduler detects process affinity and NUMA topology from Linux sysfs,
selects one logical CPU per physical core (rather than double-counting SMT
siblings), and uses disjoint CPU sets for concurrently running evaluations.
It prefers keeping each job inside one NUMA node and uses `taskset` before
starting the benchmark process. The CPU thread count of each evaluation
remains unchanged. The CPU audit and CPU training are still serial.

```bash
python -u scripts/launch_v11.py --campaign optimize-screen \
  --source-run logs/aslm-v10-native --gpus none \
  --cpu-threads 1 4 8 16 --cpu-workers 16 \
  --eval-dtypes float32 bfloat16 --output-dir logs/aslm-v11-cpu-screen
```

Use `--gpus auto` instead to include GPU evaluations before the CPU stage.
Add `--dry-run` to validate the local core topology and job count.
Parallel timings are tagged as screening measurements, never mixed with
serial measurements or promoted to independent speedup confirmation.
Confirmation and full multi-seed campaigns require `--cpu-workers 1`.
Avoid overlapping separate launchers or unrelated workloads: CPU affinity
does not reserve those cores system-wide, isolate shared memory bandwidth,
or strictly bind memory allocation to a node. Use isolated confirmation
for final performance comparisons. Existing running launchers are not
modified by updating the repository.


### Train ASLM-Delta from scratch

```bash
# Small synthetic integration test (not full-size training).
python -u scripts/launch_v11.py --campaign delta-smoke --gpus auto \
  --cpu-threads 4 --output-dir logs/aslm-delta-smoke

# Full research experiment, using Smol-sized geometry and tokenizer.
python -u scripts/launch_v11.py --campaign delta-full \
  --model smol --gpus auto --seeds 42 43 \
  --train-tokens 5000000 10000000 --rank 32 --attention-every 4 \
  --chunk 32 --k 32 --precision bfloat16 \
  --cpu-threads 8 --eval-dtypes bfloat16 --output-dir logs/aslm-delta-full
```

The default full experiment trains six models, three variants times two
seeds; each has 5M and 10M checkpoints. Use --model qwen for the larger
geometry/tokenizer experiment (not a pretrained Qwen model). The native
architecture is intentionally distinct. Its training speed, quality and
inference speed must be determined experimentally. Use --gpus none for
CPU-only testing. A direct, explicit CUDA correctness check is
python -m aslm.v11_audit --device cuda:0 --output logs/v11-cuda-audit.json.

```bash
watch -n 15 python scripts/summarize_v11.py logs/aslm-delta-full
python scripts/summarize_v11.py logs/aslm-v11-confirm logs/aslm-delta-full \
  --output logs/aslm-delta-full/aggregate.json
```

Comparison requires identical evaluation hashes and training data digest,
token budgets and precision. The summary distinguishes same-checkpoint
optimization from architecture comparisons. To sample a trained model:

```bash
python -m aslm.v11_generate \
  --checkpoint logs/aslm-delta-full/smol-delta-spectral-k32-seed42-checkpoint-10000000 \
  --device cpu --dtype float32 --backend cpu-native \
  --prompt "The future of computing is" --tokens 32
```

Current V0.11 experiments are research prototypes. No speed or quality
advantage is claimed until the corresponding full benchmark passes.

## V0.12 — ASLM Native 2B

**Independent, from-scratch text-only causal language model.** The 2B
preset does not download any Qwen model, configuration, tokenizer, or
weights. A native byte-level BPE tokenizer is trained on the supplied
training corpus. The architecture is a hybrid of ASLM's compact
spectral-coordinate projections, gated delta recurrent memory, and
periodic grouped-query attention. It is not a Qwen checkpoint or a
Qwen-compatible drop-in replacement.

| Geometry | ASLM Native 2B |
|---|---:|
| Trainable parameters | 2,002,785,840 |
| Vocabulary | 65,536 |
| Hidden dimension | 2,560 |
| Layers | 40 (30 delta, 10 global) |
| Attention heads / KV heads | 20 / 5 |
| Attention head dimension / recurrent rank | 128 / 64 |
| SwiGLU intermediate width | 10,112 |
| Fixed spectral columns | 4 of 8 per input tile |
| Output embedding | Tied |
| Pilot context | 256 |

Direct compact initialization eliminates temporary dense spatial weight
matrices. Residuals, recurrent states and FFN intermediates stay in
learned spectral coordinates; the global attention head coordinates are
also learned directly. There is no explicit DCT/IDCT in ordinary
projection forward passes for this preset. This is a fixed-support
coordinate-domain network: its coordinates need not correspond to
physical frequencies, its support is not yet learned, and speed/quality
advantages remain hypotheses. Standard dense operations remain in gates,
normalization, embeddings and attention. No inference speedup or
pretrained language quality is claimed.

### Check the exact model geometry

```bash
python -m aslm.v12_config --preset 2b
```

### Prepare the native tokenizer and corpus

```bash
python -u -m aslm.v12_data --source wikitext103 \
  --vocab-size 65536 --tokenizer-docs 200000 \
  --context 256 --tokens 10000000 --output data/aslm-native-2b
```

This is a pilot corpus, not enough to pretrain a useful 2B language model.
For substantially larger pretraining, use `--train-file path/to/train.txt`
(or several text files); the tokenizer is trained from the training split
only. Use legally accessible, deduplicated and filtered data; hold out
independent validation data separately. Prepared windows and tokenizer
are checksummed. No data are automatically repeated. The 2B preset
requires the actual tokenizer vocabulary to reach 65,536 entries.

### Run a full-shape distributed pilot

Requires PyTorch with FSDP2 (tested APIs target recent PyTorch 2.x),
transformers, datasets and tokenizers. The launcher waits for all eight
GPU slots using existing cooperative GPU locks. No running external
processes are terminated.

```bash
python -u scripts/launch_v12.py --gpus auto --world-size 8 -- \
  --preset 2b --data data/aslm-native-2b --device cuda \
  --precision bfloat16 --micro-batch 1 --accumulation 4 \
  --tokens 131072 --save-every 16 --log-every 1 \
  --output logs/aslm-native-2b-pilot
```

FSDP2 shards parameters, gradients, and AdamW optimizer states; each
block is a sharding group, with activation recomputation enabled.
At 2B parameters, unsharded FP32 parameters, gradients, and two Adam
moments require approximately 32 GB (decimal) before activations.
Eight-way sharding reduces the ideal persistent-state total to about
4 GB per GPU, excluding communication, full-layer all-gathers, activations
and allocator overhead. Actual peak CUDA memory is reported per run.
Full-shape GPU testing is required; the CPU CI tests the tiny geometry.

The pilot uses 8,192 predicted tokens per optimizer step and sixteen
steps. Training budgets must be divisible by the global step budget.
Checkpoints contain sharded model and optimizer state plus immutable
data/tokenizer digests. Each full 2B Adam checkpoint can occupy roughly
24 GB on disk. Resume with the same world size, tokenizer, data and
optimization settings but a larger token target:

```bash
python -u scripts/launch_v12.py --gpus auto --world-size 8 -- \
  --preset 2b --data data/aslm-native-2b --device cuda \
  --precision bfloat16 --micro-batch 1 --accumulation 4 \
  --tokens 1048576 --save-every 128 --log-every 10 \
  --resume logs/aslm-native-2b-pilot/checkpoint-131072 \
  --keep-checkpoints 1 --prune-resume-checkpoint \
  --output logs/aslm-native-2b-1m
```

### V0.12.1: automatic checkpoint rotation

Each distributed save is staged in a `checkpoint-N.incomplete` directory,
then atomically renamed after the distributed checkpoint and tokenizer
metadata are finalized. By default `--keep-checkpoints 1` retains only the
newest complete checkpoint in the current run. Older checkpoint tensor
shards (including optimizer state) are deleted **after** the replacement
commits. Metadata, tokenizer files and training logs remain available.
Set a larger retention count or `--keep-checkpoints 0` to retain all.

When resuming across run directories, `--prune-resume-checkpoint` explicitly
includes the source checkpoint in retention. Never use it if the source
checkpoint must remain independently resumable. Unrelated experiments,
pretrained caches and V0.10 baselines are never scanned or removed.

On a failed worker-group exit the GPU launcher removes ASLM-owned partial
checkpoint staging directories lacking finalized DCP metadata. It preserves
a potentially recoverable staging directory if DCP metadata exists.
No complete checkpoint is removed merely because training failed.

**Peak disk budget:** safe rotation needs room for both the old and new
checkpoint during the save, about 48 GB (decimal) for two 2B Adam states,
plus other files. The stable checkpoint footprint is about 24 GB. This
protects the last valid checkpoint; it cannot bypass a filesystem quota.

### V0.12.2: validate destination storage before continuing

Use an authorized, persistent project filesystem with sufficient free
space **and quota** for two full checkpoints. A filesystem's reported
free capacity is not proof of available user/project quota. Set the
training `--output` to an absolute path on that filesystem. Existing
`--resume` checkpoints may be on a different filesystem.

On a resumed run, add `--save-on-resume` to write a full checkpoint at
the original token cursor before any optimizer steps. The original
checkpoint remains recoverable until a strictly newer save commits.
This is a full-size write, not a cheap probe; choose the destination
accordingly. A later save still requires room for safe rotation.

The launcher writes persistent rank stdout/stderr and elastic error
records outside the training output, by default at `OUTPUT.ranks`.
Use `--rank-log-dir /path/to/unique/rank-logs` **before** the training
argument separator to keep diagnostics on a separate filesystem.
Incomplete-save cleanup now prints detailed errors and distinguishes
removed shards from a failed audit-record write. The original training
failure cannot be inferred solely from an unsuccessful cleanup.

Consolidate a checkpoint for portable inference or the existing evaluation
suite (allow ~8 GB for FP32 weights on disk and sufficient CPU memory).
Use the latest retained checkpoint; the following is the 131,072-token
pilot example, before any continuation that prunes it:

```bash
python -m aslm.v12_export --checkpoint logs/aslm-native-2b-pilot/checkpoint-131072 \
  --output logs/aslm-native-2b-portable
python -m aslm.v11_generate --checkpoint logs/aslm-native-2b-portable \
  --device cuda:0 --dtype bfloat16 --backend reference --delta-backend torch \
  --prompt "Artificial intelligence is" --tokens 32
```

For WikiText-trained checkpoints, use `aslm.v11_benchmark` with
`--corpus wikitext103 --suite fast50 --limit 50 --windows 50`.
Treat short-training accuracy as a sanity check, not a measure of a
converged base model. The same-tokenizer dense control and long-context
quality/scaling experiments are follow-up research, not demonstrated
results.


## V0.13 — GPU-only quality first

V0.13 preserves the native V0.12 architecture and trained weights. It changes
the research workflow: establish general language-model quality on public
standard benchmark subsets **before** benchmarking GPU optimization. There
are no CPU inference benchmarks in this campaign. The earlier custom Fast50
is not interchangeable with these public benchmark scores.

### Standard Fast-50 screening

| Benchmark | Evaluation |
| --- | --- |
| MMLU-Pro | Pinned harness leaderboard multiple-choice task |
| MMLU-Redux | Pinned harness task; explicit clean Redux 2.0 fallback if absent |
| C-Eval | Pinned harness validation tasks |
| SuperGPQA | Public dataset, letter-choice likelihood; repository names its benchmark split train |
| IFEval | Official harness strict/loose prompt and instruction metrics, short greedy output |
| MMMLU | Public multilingual dataset, balanced across 14 language configurations |

The harness is pinned to 0.4.11. Each benchmark receives **50 total examples**,
not 50 for every subject/language. The shared sample manifest includes task
names, indices, row-content digests and a seed. All models see the same raw
text and sample IDs, zero shots, BF16 by default, context up to 2048 tokens and
at most 256 greedy generated tokens. Multiple choice is scored by
continuation log likelihood. This protocol is deliberately a quick,
reproducible *screen*, not an official Qwen instruction-mode reproduction:
different tokenizers, lack of chat templates, limited generation, smaller
samples and different decoding procedures affect results. User-provided
published scores are shown separately with `summarize_v13.py --published`.
For a full-quality claim use larger independent samples and official
benchmark-specific evaluation protocols.

Optional GPQA, MMLU-ProX and Global PIQA resolve only if vetted harness tasks
are installed. Thinking-mode, long-context, translation and interactive
agent benchmarks from the Qwen table are not implemented as fabricated
multiple-choice proxies. Missing data, unsupported tasks, and failures are
recorded. In particular, a partial native quality run cannot authorize speed
optimization. SuperGPQA and MMMLU adapters use the public benchmark datasets
with explicit letter scoring. The Redux fallback uses
`fxmarty/mmlu-redux-2.0-ok` (only clean annotated items), recorded as such in
the manifest; do not compare it directly with official full Redux numbers.

### 1. Quality campaign on idle GPUs

Use your existing CUDA-enabled Python environment. Install the optional
benchmark dependencies without downloading a second copy of PyTorch if the
installed version satisfies the requirements. Large HF model caches can
consume substantial disk space; check your project quota first.

```bash
python -m pip install --no-cache-dir -e '.[v13]'
python -m nltk.downloader punkt_tab
python -u scripts/launch_v13.py --campaign quality \
  --checkpoint logs/native-portable-bf16 \
  --models Qwen/Qwen3.5-2B Qwen/Qwen3.5-0.8B \
  --gpus auto --dtype bfloat16 --limit 50 --seed 2027 \
  --output-dir logs/aslm-v13-quality
```

Add `Qwen/Qwen3-1.7B Qwen/Qwen3-4B-Instruct-2507` to the model list to
evaluate all four reference models. Or use `--models` with no arguments
to evaluate only the native checkpoint. No duplicate checkpoint is written.
The launcher uses cooperative idle-GPU locks and respects visible devices.

```bash
python scripts/summarize_v13.py logs/aslm-v13-quality --published
```

### 2. Optimize only the evaluated checkpoint

| Stage | Implementation |
| --- | --- |
| V0.13.0 | Separate end-to-end CUDA profiler; synchronized warmup and timed repeats |
| V0.13.1 | Experimental static KV/delta CUDA Graph single-token decode |
| V0.13.2 | Prepacked native spectral gather and compact matrix-vector/GEMM |
| V0.13.3 | Grouped batched QKV, KV and gate/up projections with separate supports |
| V0.13.4 | Existing native Triton delta recurrence, independently screened |
| V0.13.5 | Native compact INT8 arithmetic through the existing integer GEMM path |
| V0.13.6 | Matched standard benchmark metrics, per-question regression checks, deterministic token digests and independent confirmation |
| V0.13.7 | GPU-only measurements; no CPU benchmarking |

The grouped and packed implementations retain the trained supports. The
graph uses static masked KV buffers and fixed recurrent buffers. It is an
experimental engine and may fail capture, exactness or speed gates. INT8
is an approximate arithmetic candidate, not assumed exact. Profiling is
outside the measured repeat timing. The optimization launcher screens each
candidate on the identical quality manifest first, then measures throughput
only for passing candidates on the GPU used for the reference measurement.

```bash
python -u scripts/launch_v13.py --campaign optimize \
  --checkpoint logs/native-portable-bf16 \
  --quality-run logs/aslm-v13-quality \
  --gpus auto --dtype bfloat16 --tokens 128 --repeats 3 \
  --output-dir logs/aslm-v13-optimize
python scripts/summarize_v13.py logs/aslm-v13-optimize
```

The quality gate refuses incomplete/mismatched samples, truncation,
metric regressions and per-question correctness regression. Exact decode
digests and at least three stable repeats are separately required for an
engine to be eligible for confirmation. No acceleration is claimed solely
because a kernel exists.

### 3. Independent confirmation

Use a distinct seed and new held-out sample manifest, and a distinct
decode prompt set. The example uses the packed engine; replace it with a
candidate that earned `confirmable=True` in the first screen.

```bash
python -u scripts/launch_v13.py --campaign quality \
  --checkpoint logs/native-portable-bf16 --models \
  --gpus auto --dtype bfloat16 --limit 50 --seed 2028 \
  --exclude-manifest logs/aslm-v13-quality/manifest.json \
  --output-dir logs/aslm-v13-quality-confirm
python -u scripts/launch_v13.py --campaign optimize \
  --checkpoint logs/native-portable-bf16 \
  --quality-run logs/aslm-v13-quality-confirm --engines packed \
  --prompt-set confirmation --seed 2028 --gpus auto --dtype bfloat16 \
  --tokens 128 --repeats 3 --output-dir logs/aslm-v13-optimize-confirm
python scripts/confirm_v13.py logs/aslm-v13-optimize logs/aslm-v13-optimize-confirm \
  --engine packed --output logs/aslm-v13-confirmation.json
```

The result is a two-screen, finite-sample GPU speed confirmation, not evidence
of equivalence to a commercially pretrained model or a guarantee on every
GPU. Quality at 1M training tokens is expected to be far below pretrained
2B controls. Continue the existing native training checkpoint on an
adequate, clean training corpus before drawing architectural quality
conclusions. This version does not automatically start expensive retraining,
delete existing checkpoints, or assert GPU gains before measured results.

### Tests

`python -m unittest discover -s tests -p 'test_v13*.py' -v`
includes deterministic protocol checks, tiny numerical parity checks,
offline harness integration and an optional CUDA Graph correctness check.
CPU-only CI exercises numerical correctness, not CPU throughput.


### V0.13.1 — Resume and empty-subject correction

Fast-50 may select fewer subjects than a benchmark contains. Legacy
manifests could include subjects with empty index lists; the harness
interpreted those as full-subject evaluations, making MMLU-Redux and
C-Eval fail their sample-count checks. V0.13.1 excludes empty leaves
before invoking the harness, verifies returned document IDs, and
preserves existing nonempty sample IDs and manifest digests.

After the original quality campaign exits (no running/queued jobs),
resume its existing directory with the original checkpoint, model list,
dtype, context and generation settings:

```bash
python -u scripts/launch_v13.py --campaign quality --resume \
  --checkpoint logs/native-portable-bf16 \
  --models Qwen/Qwen3.5-2B Qwen/Qwen3.5-0.8B \
  --gpus auto --dtype bfloat16 --max-context 2048 --max-gen 256 \
  --output-dir logs/aslm-v13-quality
```

The evaluator validates model/checkpoint/revision, manifest, protocol,
GPU class and per-example sample coverage before retaining completed
benchmark rows. It reruns incomplete rows only (or recomputes if a
pretrained revision cannot be verified); prior logs are appended, not
overwritten. No dataset redraw or checkpoint training is involved.

## V0.14 — Progressive spectral replacement

**Experimental Qwen3.5-2B-derived track**, separate from the independently
trained native ASLM architecture. The original model and native checkpoints
are unchanged. The pretrained teacher revision, tokenizer, embedding, LM head
and untouched backbone weights are preserved. The replacement uses per-input
DCT-block selected coefficients with a compact matrix multiplication; the
residual stream stays spatial. Native rank-reduced delta memory uses ASLM's
causal chunk solver with newly distilled spectral QKV/output projections and
the original causal convolution/gate initialization.

| Stage | Experiment |
| --- | --- |
| 0.14.0 | Real CUDA smoke: full-rank FFN, cache, gradient and positionless checks |
| 0.14.1–2 | Single FFN with teacher activation/output MSE distillation |
| 0.14.3 | Progressive FFN coverage: 1, 4, 8, 24 layers |
| 0.14.4 | Native delta recurrence: single mixer, then remaining 17 |
| 0.14.5 | Teacher soft-logit KL + next-token CE; last accepted layer by default |
| 0.14.6 | No-RoPE ablation (causality, convolution and recurrence remain) |
| 0.14.7 | Independent six-benchmark Fast-50, held-out LM, synchronized GPU decode |

One-command gated experiment (existing Python environment with V0.13
dependencies; install V0.14 extras only if necessary). The launcher waits for
one idle permitted physical GPU, runs the actual 2B smoke, and automatically
continues only when the smoke succeeds. Training groups are tried with K6/8,
then higher retention as necessary, rolling back rejected changes. Full-rank
FFN conversion is a compatibility control, not compression. The default
validation gate is at most 10% relative held-out perplexity increase and a
numerical cached-vs-uncached logit audit. Rejected branches are marked as such;
the highest passing candidate, not an unverified 24-layer conversion, is
evaluated independently. The final per-benchmark quality margin is 4 percentage
points; Fast-50 cannot establish statistical equivalence.

```bash
python -u scripts/launch_v14.py --gpus auto -- \
    --model Qwen/Qwen3.5-2B --dtype bfloat16
```

Use `--smoke-only` after the separator to stop after numerical smoke, or
`--exclude-manifest path/to/previous/manifest.json` to enforce non-overlap with a
previous six-benchmark Fast-50 manifest. Inspect progress:

```bash
python scripts/summarize_v14.py "$(cat logs/v14-latest.txt)"
```

The training data use WikiText103 train; validation and independent LM
evaluation use distinct validation/test splits. Standard evaluation uses the
same six benchmark tasks and raw non-thinking protocol as V0.13; these subsets
are not comparable to published full-suite Qwen scores. Candidate and teacher
share exactly the same evaluation manifest. The positionless model is a separate
ablation, not promoted automatically. GPU decoding is greedy, synchronized,
fixed-length, with repeat stability and a cache audit; numerical parity does
not imply exact agreement with the teacher. Both model instances reside on the
same GPU during distillation and evaluation, so absolute allocator peak includes
both. Only a final compact replacement patch is saved; no original weights or
optimizer checkpoints are duplicated. Load it against the pinned teacher
revision via `aslm.v14_campaign.load_patch`. No quality or speed result is
claimed before the GPU campaign completes.

The CI workflow runs numerical unit tests (not CPU throughput tests) with a
tiny Qwen3.5 configuration and Transformers 5.2.0. Actual full-size CUDA
results must be measured independently.

### V0.14.1 — Transformers recurrent-cache compatibility

Qwen3.5's recent Transformers DynamicCache stores each recurrent
layer's convolution and recurrent tensors in dictionaries keyed by
state number (Qwen uses state 0). V0.14.1 unwraps both state tensors,
honours reset flags, and updates the multi-state cache with only
new tokens and the explicit convolution kernel length. The legacy
cache and earlier tensor-based DynamicCache remain supported.
CI tests all three cache conventions and uses actual tiny Qwen3.5
models across pinned Transformers 5.2, 5.8 and 5.20 releases.
The full-size CUDA smoke continues to gate training.

### V0.14.2 — BF16 cache-parity diagnostics and precision fallback

The full-size CUDA experiment exposed a cached/uncached numerical gate
failure after successful local and logit distillation. The gate remains
unchanged (relative logit RMS 0.025 for BF16, 0.003 for FP32, with the
existing near-tie rule). Smoke now writes `smoke.json` even on failure,
including token positions, RMS, maximum error and layer-level traces.
Auto precision mode first tries native precision and then FP32 arithmetic
inside each replacement (compact weights and residual outputs stay BF16);
if necessary smoke retries a full-rank compatibility geometry. All
progressive stages still start at the requested compression geometry,
with independent quality and cache checks before acceptance. The patch
records the selected precision per operator. The positionless alternative
is independently gated and cannot block a valid with-RoPE model.
FP32 arithmetic may reduce speed and must be benchmarked, not treated
as acceleration by assumption. Use `--operator-precision native` or
`--operator-precision fp32` to explicitly choose a mode.

If the smoke model fails only after its one-step logit distillation,
the exact pre-KD weights are restored and audited first. A passing
pre-KD model can advance to progressive training, while the smoke KD
attempt remains explicitly rejected. The subsequent campaign's KD
stage independently verifies the trained model and rolls back failures.

## V0.15 — Activation-aware spectral replacement

V14's K8 full-rank spectral operators are not compression. V15 starts from the
pinned dense Qwen3.5-2B teacher and keeps the original recurrence, full attention,
RoPE, embeddings and output head. It tries **each of the 24 FFNs individually**,
with K4/K6/K7. Coverage-first allocation installs K7 sequentially, synchronizes,
retries remaining dense layers, and only then tries lowering accepted ranks to
K4/K6. A rejected rank reduction restores the prior compressed layer. Rejected
initial replacements remain genuinely dense; K8 is an audit only.
V14 and standalone native ASLM remain available.

For an input block with uncentered activation covariance C and weight W,
regularize C, then eigendecompose C^(1/2) W^T W C^(1/2).
If U_k contains its leading k eigenvectors, the encoder E=C^(-1/2) U_k and
decoder D=W C^(1/2) U_k minimize the regularized block output reconstruction
error. The shared gate/up encoder uses the joint Gram matrix. Down projection
uses post-SwiGLU activation covariance. This is optimal for the isolated
regularized block objective, not for the entire nonlinear network. Local
distillation learns the retained continuous subspace and compact weights.
K is selected by quality gates, not a discrete learned mask.
Optional fixed DCT support control: `--methods learned dct`.

- Genuine V14 compressed FFN isolated profile (`--v14-patch`), dense K8 restore.
- Current-student-prefix activation calibration, teacher function and residual
  alignment, local best-checkpoint selection and end-to-end K7 recovery.
- BF16 compact projections with FP32 accumulation and FP32 master training
  parameters. Gate/up share one transform and packed projection. Optional
  Triton fused input transform/packing + cuBLAS or fused single-token transform + split-K compact GEMV (no dense weight
  reconstruction); use only if numerically audited and faster than compact GEMM.
- All converted FFNs participate in rotating end-to-end KL, hidden-state
  alignment and CE synchronization panels. No full-size Adam checkpoint.
  Log-linear main LR 1e-3 to 5e-5; basis LR is 0.1 times main LR.
  Failed quality updates roll back. Dense attention weights remain frozen.
- Independent held-out LM, cache parity, synchronized cached decode and matched
  six-benchmark Fast50 and Fast500 screening. Fast500 excludes Fast50; if fewer
  than 500 distinct examples remain in a benchmark (e.g. IFEval), report actual
  N. Neither suite is used to tune the model. Raw prompts, not published Qwen
  instruct scores. A screening margin is not statistical equivalence.
- One final compact patch, no older checkpoints generated or removed. GPU
  speed claims require passing both benchmark gates and held-out LM/cache
  audits; 2x is a target, never assumed.

Run from repository root with the existing PyTorch/Transformers/lm-eval
environment. The launcher reserves one idle permitted GPU, runs a real GPU
smoke test (full-rank numerical check, compressed local backward and full-model
KD backward, cache parity and kernel probe), then automatically trains and
evaluates. Set `--smoke-only` for smoke alone.

```bash
PY=python
RUN="logs/aslm-v15-$(date +%Y%m%d-%H%M%S)"
nohup "$PY" -u scripts/launch_v15.py --gpus auto --output-dir "$RUN" -- \
    --model Qwen/Qwen3.5-2B --dtype bfloat16 --ks 4 6 7 \
    --local-steps 120 --lr-start 1e-3 --lr-end 5e-5 \
    --sync-steps 12 --sync-sweeps 2 > "${RUN}.launch.log" 2>&1 &
```

Add `--v14-patch PATH/candidate-patch.pt` to profile the isolated V14
compressed FFN (requires the same pinned revision). The default two passes maximize layer coverage before reducing ranks (use
`--allocation greedy --passes 1` for direct K4/K6/K7 comparison, or
`--passes 1` for coverage-only screening). Add `--extra-windows 256` for a
bounded streaming FineWeb-Edu supplement if dataset access is available.
Use `--revision SHA` to reproduce a specific pinned teacher.

```bash
RUN=$(cat logs/v15-latest.txt)
tail -F "${RUN}.launch.log"
python scripts/summarize_v15.py "$RUN"
```

Outputs: `smoke.json`, `status.json`, `v14-isolated.json`,
`operator-profiles.json`, `candidate-patch.pt`, independent manifests and
per-model quality JSON, and `summary.json`. Inspect the actual compressed
layer count, mixed-rank allocation, parameter count and qualified speedup.
The fused kernel is experimental; CPU CI cannot confirm CUDA performance.

### Resume Fast-500 with all available GPUs

A saved V15 campaign can be resumed **without repeating training**, using one
replica per idle permitted GPU. The coordinator distributes independent
requests dynamically, retains the original no-padding, single-request
reference decoding and lets the original lm-eval harness aggregate all metrics
(including IFEval instance-level metrics). Completed benchmark rows are
validated against the exact saved manifest, model revision, parameter count and
protocol before reuse. Candidate weights and selected runtime backends come
from the saved patch; replicas run a small cross-GPU numerical smoke probe.

```bash
PY=python
RUN=$(cat logs/v15-latest.txt)
nohup "$PY" -u scripts/resume_v15_fast500.py --run "$RUN" \
    --gpus auto --takeover --handoff-wait 900 \
    > "${RUN}.fast500-parallel.log" 2>&1 &
tail -F "${RUN}.fast500-parallel.log"
```

With `--takeover`, only the matching own-user legacy V15 process is stopped,
after it writes its next completed benchmark row. The original process remains
running if no checkpoint boundary appears before the timeout. Set
`--handoff-wait 0` only if you accept restarting the unfinished benchmark
immediately. A running evaluation cannot be modified in-place.

GPU discovery respects CUDA_VISIBLE_DEVICES and shared reservation locks; busy
cards are not taken from other processes. CPU cores are apportioned from the
actual scheduler affinity, with separate CPU sets and tokenizer thread budgets
per worker. By default PyTorch intra-op threads are capped at four per GPU to
avoid oversubscription. The log shows the GPU count and CPU allocations; actual
utilization depends on generation/preprocessing demand. No model/data
parallelism claim: this accelerates independent test requests, not per-token
model decoding. Parallel outputs update the original Fast500 report and
summary; single-GPU throughput measurements are not replaced with aggregate
multi-GPU throughput.

GPU worker smoke is performed on the target machine; CPU CI checks request
routing and original-adapter compatibility. Failed jobs can be resumed by
rerunning the command, retaining completed metrics. A partially evaluated
benchmark may need to be rerun.

### V0.16.1 — Full single-GPU Colab screening (experimental)

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/vtavakkoli/ASLM/blob/main/notebooks/ASLM_V161_Full_Colab.ipynb)

The full notebook supports the Tesla T4 (FP32) and modern BF16 GPUs with
approximately 14 GiB or more visible VRAM. It runs one model on CUDA at a
time; exact, unquantized teacher targets are cached on disk for panel KD.
Default K7 converts all 24 FFNs; choose K6 or K4 in the first settings cell
for a separate run. It runs paired held-out LM, GPU decode throughput, five
greedy text-generation probes and six matched Fast50 benchmarks by default.
The T4 pilot uses 32 local updates per layer and up to 24,576 global input-token
exposures within a 60-minute recovery budget. The overall run may take longer.
It exports JSON reports and logs automatically, even after Python-level errors.
A saved checkpoint is retained in the temporary runtime but excluded from the
ZIP. The screening is not a full Fast500 quality or acceleration claim.

### V0.16 — Forced full-FFN spectral recovery (experimental)

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/vtavakkoli/ASLM/blob/main/notebooks/ASLM_V16_Colab.ipynb)

**Colab pilot:** use the notebook for a one-GPU smoke test, a reduced K7
24-FFN recovery run on suitable BF16 hardware, and fresh same-GPU baseline
evaluation. It does not need the V15 LRZ artifact. Optional matched Fast50
and automatic download of a lightweight result ZIP at the end of the run are included.
Python-level failures also trigger export of partial logs and status. The pilot is not the full
three-rank, million-exposure campaign.

V0.15 retained seven K7 FFNs; its Fast500 quality and end-to-end speed gates
did not qualify. V0.16 instead **forces every one of the 24 FFNs** into the
compact learned spectral basis for each requested K7/K6/K4 candidate.
Attention, recurrence, embeddings and the vocabulary head remain the original
Qwen operators. This is a progressively converted Qwen model, not a fully
native spectral language model.

- Fit the gate/up and nonlinear down projections using streaming, regularized
  compact-domain least squares, keeping only held-out improvements.
- Refine individual FFNs with FP32-master/BF16 execution and low-LR decay.
- Run end-to-end rotating-panel logit/hidden-state distillation; preserve the
  forced rank even when an individual update is rolled back.
- Select the smallest complete, cache-valid rank within the validation PPL
  margin, or the best validation PPL if none meets it.
- Recheck held-out LM, GPU decode, cache consistency and matched Fast50.
  The original V15 teacher Fast50 is reused only with matching metadata.
  Fast500 is a separate requirement; this campaign does not make a final
  quality-preserving speedup claim.
- Use permitted, idle GPUs for independent layer fitting, concurrent rank
  recovery and parallel Fast50. The 1M target counts repeated **input-token
  exposures during global KD**, not unique corpus tokens or optimizer steps.
  The three-hour budget is a target with time-limited stages; insufficient
  time or devices may yield partial results rather than false success.

```bash
PY=python
SOURCE=$(cat logs/v15-latest.txt)
RUN=logs/aslm-v16-$(date +%Y%m%d-%H%M%S)
nohup "$PY" -u scripts/launch_v16.py --source-run "$SOURCE" \
    --gpus auto --hours 3 --ranks 7 6 4 --sync-tokens 1000000 \
    --output-dir "$RUN" > "${RUN}.launch.log" 2>&1 &
tail -F "${RUN}.launch.log"
```

The launcher runs a real-GPU local recovery smoke test before the full campaign.
Use `--smoke-only` for the preflight alone. Monitor progress with
`python scripts/summarize_v16.py "$(cat logs/v16-latest.txt)"`.
Only the selected new weight checkpoint is retained after selection; previous
runs are left untouched. This release adds CPU numerical regression tests;
GPU behavior and quality must be confirmed on the target hardware.


## V0.17 — ASLM-376M native student

The V0.17 model replaces the entire decoder architecture with a native student, not a patch to a Qwen checkpoint. The teacher provides soft targets and token-relationship targets only. Its tokenizer is retained, and the student's vocabulary factors receive a sampled-PCA initialization from teacher embeddings.

| Component | Trainable parameters (248,320 vocabulary) |
|---|---:|
| Shared factorized input/output vocabulary, rank 256 | 63,963,136 |
| 24 native K32 spectral FFNs | 237,109,248 |
| 18 rank-64 recurrent delta mixers | 57,509,568 |
| 6 grouped-query attention mixers (RoPE) | 17,694,720 |
| RMS normalization | 75,264 |
| **Total** | **376,351,936** |

The 1,536-wide residual stream uses compact half-width spectral projections directly in native coordinates, with no dense weight reconstruction. The 256-dimensional tied output head is a quality/expressivity tradeoff. The FFN width (4,288 at this vocabulary size) is calculated under a strict 20% teacher parameter budget. Every parameter is trainable; native spectral support is fixed, not learned in this experiment.

### Progressive training

| Stage | Hard CE | Grouped KL | Intermediate relation MSE | Learning rate |
|---|---:|---:|---:|---|
| Representation | 0.50 | 0.25 | 0.25 | 3e-4 → 2e-4 |
| Distribution | 0.20 | 0.70 | 0.10 | 2e-4 → 8e-5 |
| Consolidation | 0.45 | 0.50 | 0.05 | 8e-5 → 5e-5 |

Teacher top-128 probabilities **plus the complementary tail mass** define a coarsened KL objective at temperature 2. Six equally spaced teacher/student layer taps compare normalized token-token Gram matrices, so different hidden widths are permitted. Separate official WikiText-103 splits provide training, validation and independent test windows. Cache teacher targets first; then unload the teacher. FP32 master parameters and AdamW; BF16 autocast on supported GPUs, FP32 on T4. The time limit is for optimizer steps, not corpus preparation, checkpointing or evaluation. A single validation-selected checkpoint is retained; time-limited runs are explicitly reported.

### Run

```bash
git pull origin main
python -m pip install -e '.[v17]'
python -m nltk.downloader punkt_tab punkt
python -m aslm.v17_config
CUDA_VISIBLE_DEVICES=0 python -u -m aslm.v17_campaign --smoke --output logs/v17-smoke
CUDA_VISIBLE_DEVICES=0 python -u -m aslm.v17_campaign \
  --steps 7813 --train-windows 1024 --context 128 --keep 32 \
  --max-train-minutes 90 --output logs/v17-native-376m
```

The smoke pass must finish with a successful cache audit before starting a full run. The default 7,813 steps target 1,000,064 input-token exposures (250,016 supervised suffix targets) across 1,024 distinct windows; the time budget may stop earlier. This is a feasibility pilot, not sufficient training for production-quality language understanding. Increase distinct corpus windows and training tokens for a serious quality experiment, and verify on a separate corpus/seed before claiming competitive performance.

Results: `training.json` (learning curves, actual token counts and selected stage), `student.pt` (FP32 native student, no teacher weights), `results.json` (held-out PPL, cache audits, greedy GPU speed and five text samples), matched teacher/student Fast50 JSON files. The Colab notebook first runs a real-GPU smoke test, then full training and evaluation and automatically downloads a results-only ZIP. The checkpoint must be saved separately (optional Drive copy). GPU throughput is measured with one model resident at a time; the raw-prompt Fast50 subsets are not comparable to published full-suite instruct/thinking scores. No GPU acceleration or quality-preservation result is claimed before measurement.

```bash
python -m aslm.v17_generate --checkpoint logs/v17-native-376m/student.pt \
  --prompt "Artificial intelligence is" --tokens 128 --device cuda:0
```

CPU numerical verification: `python -m unittest discover -s tests -p test_v17.py -v`; reproducible full-size count/cache audit: `python scripts/audit_v17.py` after editable installation.


## V0.18 — Global Delta-Spectral Attention

| Component | V0.17 | V0.18 default |
|---|---:|---:|
| Native delta layers | 18 | 18 |
| Global attention layers | 6 | 6 |
| Candidate head width | 96 | 64 |
| Active attention/KV width | 96 | 48 |
| FFN width | 4,288 | 4,288 |
| Trainable parameters | 376,351,936 | 375,173,056 |
| Reduction from pinned Qwen teacher | 80.001% | 80.063% |
| Global KV BF16, 4,096 tokens, batch 1 | 36 MiB | 18 MiB |

Each KV group learns shared scores for candidate coordinate pairs. Query heads in the same group select identical pairs; keys and values use that same support. Selected pairs preserve original rotary frequencies (rather than being renumbered). Soft full-bank representation training is followed by fixed-size hard top-k routing with straight-through score gradients, then low-LR consolidation. The support is learned at training time and deterministic across tokens at inference, which avoids stale or incompatible per-token cache supports. This is native head-coordinate selection, **not an FFT over the token axis**.

Q/K/V weight rows and output columns are physically selected and prepacked for cached inference. Native GQA is attempted on supported CUDA half/BF16 GPUs; the fallback repeats temporary operands but not persistent KV state. The logical global cache reduction does not imply the same reduction in total GPU memory: FP32 recurrent state is retained and packed attention weights add runtime storage (about 49.5 MB FP32, 24.8 MB BF16 at the default rank). A separate positionless experiment removes explicit RoPE only from the six global layers; causal masking and ordered delta recurrence are retained. The fixed-support control uses the same rank but no trainable routing scores.

All variants use the original V17 hard-label/teacher grouped-KL/relational KD objective, seed and data protocol. Reuse an immutable teacher target directory via `--teacher-cache`; this avoids retracing the teacher on every ablation. Train from fresh initialization for each variant and compare selected-step budgets, not merely nominal runtime limits.

```bash
git pull origin main
python -m pip install -e '.[v18]'
python -m nltk.downloader punkt_tab punkt
python -m aslm.v18_config
CUDA_VISIBLE_DEVICES=0 python -u -m aslm.v18_campaign --smoke --output logs/v18-smoke
# Proceed only if smoke results.json status is completed.
CUDA_VISIBLE_DEVICES=0 python -u -m aslm.v18_campaign --global-rank 48 \
  --steps 7813 --train-windows 1024 --max-train-minutes 90 --output logs/v18-r48
```

Matched comparison (optional; each model requires its own training and evaluation, but teacher targets are shared):

```bash
CUDA_VISIBLE_DEVICES=0 python -u -m aslm.v17_campaign --teacher-cache logs/v18-r48 \
  --steps 7813 --train-windows 1024 --max-train-minutes 90 --output logs/v18-v17-control
CUDA_VISIBLE_DEVICES=0 python -u -m aslm.v18_campaign --teacher-cache logs/v18-r48 --no-rope \
  --steps 7813 --train-windows 1024 --max-train-minutes 90 --output logs/v18-no-rope
CUDA_VISIBLE_DEVICES=0 python -u -m aslm.v18_campaign --teacher-cache logs/v18-r48 --fixed-support \
  --steps 7813 --train-windows 1024 --max-train-minutes 90 --output logs/v18-fixed
python scripts/compare_v18.py logs/v18-v17-control logs/v18-r48 logs/v18-no-rope logs/v18-fixed \
  --output logs/v18-comparison.json
```

The V18 Colab notebook gates the full campaign on a full-size, actual-GPU smoke test, exports independent PPL/Fast50, generated text, GPU throughput, learned support, cache and packed-weight bytes, and automatically downloads a results-only ZIP. Optional V17/fixed-support/positionless control switches are off by default to limit GPU time. Time-limited runs are explicitly reported. Model checkpoint persistence to Drive is optional. No claim of improved accuracy or GPU throughput is made before real training and matched measurements.

CPU tests: `python -m unittest discover -s tests -p test_v18.py -v`; full-size audit: `python scripts/audit_v18.py`. These test correctness, not CPU performance.


## V0.19 — ASLM-1.787B from Qwen3.5-9B

Pinned teacher: [Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B/tree/c202236235762e1c871ad0ccb60c8ee5ba337b9a), revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a`, Transformers 5.16.1. The repository has multimodal weights, but the parameter budget uses the text-only `AutoModelForCausalLM` (8,953,803,264 parameters, verified using the official config on the meta device), not the vision tower.

| Component | V0.18 | V0.19 |
|---|---:|---:|
| Native parameters | 375,173,056 | 1,786,978,176 |
| Blocks | 24 | 32 |
| Hidden dimension | 1,536 | 3,072 |
| Vocabulary factor rank | 256 | 768 |
| Delta layers | 18 | 24 |
| Global spectral layers | 6 | 8 |
| Candidate → active head width | 64 → 48 | 96 → 64 |
| FFN width | 4,288 | 8,576 |
| BF16 parameter bytes | 0.75 GB | 3.57 GB |

The wider student uses native K32 FFN and delta projections, learned global frequency-pair routing, and the same grouped KL + hard CE + six relational taps as V18. The cached teacher has top-256 logits plus a tail bucket (FP32 log probabilities) and BF16 token-relation targets. FineWeb-Edu streamed educational web text is the default training corpus; WikiText-103 has separate validation/test splits. A 10M exposure pilot is not sufficient to guarantee competitive quality. Default 8,192 distinct 256-token windows provide about 2.1M distinct-window input tokens; repeated exposure and supervised suffix token counts are reported separately.

### Hardware and running

Requirements: native-BF16 CUDA, 24GB-class GPU per teacher replica; FSDP2 student training on at least four 24GB GPUs is recommended, or one 40GB/80GB GPU with activation checkpointing. T4 is not appropriate for this 9B BF16 experiment. Model storage alone is ~19GB for downloaded teacher files and ~3.57GB for one selected BF16 student checkpoint. Optimizer/master parameter/gradient arrays are estimated at 28.59GB before sharding and other allocations. FSDP uses FP32 gathered parameters and BF16 autocast to keep frequency-score ordering consistent. GPU feasibility must be confirmed by smoke.

```bash
git pull origin main
python -m pip install -e '.[v19]'
python -m nltk.downloader punkt_tab punkt
python -m aslm.v19_config

# Choose only your already-allocated, idle physical GPUs.
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
RUN=logs/aslm-v19-$(date +%Y%m%d-%H%M%S)
nohup python -u scripts/launch_v19.py --workers 8 --prepare-workers 8 --output "$RUN" -- \
  --tokens 10000000 --train-windows 8192 --max-train-minutes 180 \
  > "${RUN}.launch.log" 2>&1 &
tail -F "${RUN}.launch.log"
```

The launcher runs a full-size **three-update GPU smoke** with the actual teacher/student first, then starts the pilot only if the cache/numerical evaluation passes. Teacher extraction is parallel across independent replicas, model training uses FSDP2 sharding, and evaluation uses one GPU with each model resident separately. Add `--smoke-only` before the `--` separator for only the preflight. Run with `--workers 1` on a 40GB+ native-BF16 GPU (A100/H100 class). Training time cap applies to optimizer stages only; preparation, saving and evaluation are extra. Only the validation-selected BF16 portable checkpoint is retained; optimizer state is not saved and exact interrupted training resume is not provided. The teacher cache can be reused with `--teacher-cache` in individual train/evaluate commands.

The Colab notebook checks VRAM/BF16, runs the same smoke and pilot, and downloads a ZIP of results/logs automatically. The checkpoint may be copied separately to Drive. Fast50 is the six-standard-benchmark raw-prompt subset, not published full-suite instruct/thinking scores. Actual GPU quality/speed and distributed training are pending; CPU tests verify the exact meta model parameter count and a miniature distillation, cached-decoding and checkpoint path.
