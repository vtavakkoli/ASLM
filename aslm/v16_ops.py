"""Analytical compact-weight recovery and quality-first rank selection."""
import math

import torch


@torch.no_grad()
def encoded(proj, x):
    # Match the actual reduced basis used by CompactProjection.
    z = x.float().reshape(-1, proj.blocks, 8).transpose(0, 1)
    return (z @ proj.basis.float()).transpose(0, 1).reshape(-1, proj.blocks * proj.k)


@torch.no_grad()
def ridge_fit(proj, samples, ridge=1e-2):
    """Streaming FP32 ridge around the current compact weights.

    min_D ||Z D^T - Y||² + lambda ||D-D0||².
    Solve with Cholesky; do not materialize the dense reconstructed matrix.
    """
    if ridge <= 0:
        raise ValueError("positive relative ridge required")
    prior = proj.weight.detach().float().T.contiguous()
    d, m = prior.shape
    gram = torch.zeros((d, d), device=prior.device, dtype=torch.float32)
    cross = torch.zeros((d, m), device=prior.device, dtype=torch.float32)
    for x, y in samples:
        z = encoded(proj, x)
        y = y.float().reshape(-1, m)
        if proj.bias is not None:
            y = y - proj.bias.float()
        gram.addmm_(z.T, z)
        cross.addmm_(z.T, y)
    lam = gram.diagonal().mean().clamp_min(1e-8) * ridge
    gram.diagonal().add_(lam)
    cross.add_(prior * lam)
    solution = torch.cholesky_solve(cross, torch.linalg.cholesky(gram))
    if not torch.isfinite(solution).all():
        raise FloatingPointError("nonfinite ridge solution")
    proj.weight.copy_(solution.T.to(proj.weight.dtype))


def choose_rank(rows, ratio=1.05):
    """Only complete, cache-valid forced models can be selected."""
    valid = [r for r in rows if r.get("layers") == 24 and r.get("cache_passed")
             and math.isfinite(r["ppl_ratio"])]
    if not valid:
        return None
    passing = [r for r in valid if r["ppl_ratio"] <= ratio]
    return min(passing, key=lambda r: (r["parameters"], r["ppl_ratio"])) if passing else min(
        valid, key=lambda r: (r["ppl_ratio"], r["parameters"]))
