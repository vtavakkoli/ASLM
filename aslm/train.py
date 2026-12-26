"""Train a standalone causal LM with matched token and multi-token objectives."""
import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import random
import time
import numpy as np
import torch
from torch.nn import functional as F
from .config import Config, PRESETS, VARIANTS
from .model import ASLM


def metadata(path):
    return json.loads((Path(path) / "meta.json").read_text())


def stream(path, split):
    return np.memmap(Path(path) / (split + ".bin"), mode="r", dtype="<u4")


def batch(data, size, context, horizon, rng, device):
    span = context + horizon
    if len(data) < span:
        raise ValueError(f"dataset split too small; need at least {span} tokens")
    starts = rng.integers(0, len(data) - span + 1, size=size)
    rows = np.stack([data[i:i+span] for i in starts]).astype(np.int64)
    return torch.from_numpy(rows).to(device)


def loss_for(model, rows, context, aux):
    logits, hidden, _ = model(rows[:, :context])
    vocab = logits.shape[-1]
    main = F.cross_entropy(logits.reshape(-1, vocab), rows[:, 1:context+1].reshape(-1))
    loss = main
    if aux and model.cfg.horizon > 1:
        losses = [F.cross_entropy(pred.reshape(-1, vocab),
                                  rows[:, offset:context+offset].reshape(-1))
                  for offset, pred in enumerate(model.future_logits(hidden), 2)]
        loss = main + aux * torch.stack(losses).mean()
    return loss, main


@torch.inference_mode()
def score(model, data, context, batches, batch_size, seed, device):
    rng = np.random.default_rng(seed)
    was_training = model.training
    model.eval()
    total_loss, correct, total = 0., 0, 0
    for _ in range(batches):
        rows = batch(data, batch_size, context, 1, rng, device)
        logits, _, _ = model(rows[:, :context])
        target = rows[:, 1:]
        total_loss += F.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                                      target.reshape(-1), reduction="sum").item()
        correct += (logits.argmax(-1) == target).sum().item()
        total += target.numel()
    model.train(was_training)
    nll = total_loss / total
    return {"nll": nll, "perplexity": math.exp(min(nll, 80)), "accuracy": correct / total, "tokens": total}


def save_atomic(checkpoint, output):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix(output.suffix + ".tmp")
    torch.save(checkpoint, tmp)
    tmp.replace(output)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variant", choices=VARIANTS, default="dense")
    p.add_argument("--preset", choices=PRESETS, default="small")
    p.add_argument("--data", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--context", type=int, default=128)
    p.add_argument("--tile", type=int, default=8)
    p.add_argument("--k", type=int, default=16)
    p.add_argument("--max-k", type=int, default=32)
    p.add_argument("--horizon", type=int, default=4)
    p.add_argument("--mtp-weight", type=float, default=.3)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--val-batches", type=int, default=5)
    p.add_argument("--progress-every", type=int, default=10)
    a = p.parse_args()
    if min(a.steps, a.batch_size, a.eval_every, a.val_batches, a.progress_every) < 1:
        p.error("positive steps, batch sizes and intervals required")
    if a.mtp_weight < 0 or a.lr <= 0:
        p.error("invalid objective or learning rate")
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    rng = np.random.default_rng(a.seed)
    if a.device.startswith("cuda"):
        torch.cuda.manual_seed_all(a.seed)
    # Strict FP32 reference. No TF32 or autocast in the controlled baseline.
    torch.set_float32_matmul_precision("highest")
    meta = metadata(a.data)
    d, heads, layers = PRESETS[a.preset]
    cfg = Config(vocab_size=meta["vocab_size"], d_model=d, heads=heads, layers=layers,
                 context=a.context, variant=a.variant, tile=a.tile, k=a.k,
                 max_k=a.max_k, horizon=a.horizon)
    model = ASLM(cfg).to(a.device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr)
    train, val = stream(a.data, "train"), stream(a.data, "val")
    start = time.perf_counter()
    history = []
    print(json.dumps({"config": asdict(cfg), "parameters": sum(t.numel() for t in model.parameters()),
                      "training_tokens": a.steps*a.batch_size*a.context}), flush=True)
    for step in range(1, a.steps + 1):
        model.train()
        # Alternate budgets: each progressive tier receives training signal.
        model.set_tier(low=(cfg.variant == "progressive" and step % 2 == 0))
        rows = batch(train, a.batch_size, cfg.context, cfg.horizon, rng, a.device)
        opt.zero_grad(set_to_none=True)
        loss, main_loss = loss_for(model, rows, cfg.context, a.mtp_weight)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"nonfinite loss at step {step}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        if step == 1 or step % a.progress_every == 0 or step == a.steps:
            elapsed = time.perf_counter() - start
            print(f"Train {step}/{a.steps} loss={loss.item():.4f} next_nll={main_loss.item():.4f} ETA={elapsed/step*(a.steps-step):.0f}s", flush=True)
        if step % a.eval_every == 0 or step == a.steps:
            model.set_tier(False)
            metrics = score(model, val, cfg.context, a.val_batches, a.batch_size, a.seed+1000, a.device)
            history.append({"step": step, **metrics})
            print("Validation", json.dumps(history[-1]), flush=True)
            save_atomic({"config": asdict(cfg), "state": model.state_dict(), "data": meta,
                         "args": vars(a), "history": history, "step": step}, a.output)
    print("Training complete:", a.output, flush=True)


if __name__ == "__main__":
    main()
