"""Activation-weighted block subspaces; compact BF16 GEMMs and optional fused GEMV."""
import math
import torch
from torch import nn
from torch.nn import functional as F

TILE = 8


def block_cov(x, tile=TILE):
    """Uncentred second moment (linear layers have no input centering)."""
    z = x.float().reshape(-1, x.shape[-1] // tile, tile).transpose(0, 1)
    return z.transpose(1, 2) @ z / z.shape[1]


def block_gram(w, tile=TILE):
    z = w.float().reshape(w.shape[0], -1, tile).transpose(0, 1).contiguous()
    return z.transpose(1, 2) @ z


@torch.no_grad()
def learned_basis(cov, gram, ridge=1e-3):
    """Solve min_E,D E||Wx-D E^T x||² within each independent input block.

    C = E[xx^T] + ridge*mean(diag(C))*I, scaled to unit average variance.
    U diagonalizes C^(1/2) W^T W C^(1/2).
    E=C^(-1/2) U, D=W C^(1/2) U = W C E.
    Columns sorted by decreasing activation-weighted explained energy.
    Inter-block correlations are deliberately omitted in the initializer.
    """
    s = cov.diagonal(dim1=-2, dim2=-1).mean(-1).clamp_min(1e-12)
    c = cov / s[:, None, None]
    c = (c + c.transpose(-1, -2)) * .5
    eye = torch.eye(c.shape[-1], device=c.device, dtype=c.dtype)
    c = c + ridge * eye
    ev, v = torch.linalg.eigh(c)
    ev = ev.clamp_min(ridge)
    root = (v * ev.sqrt()[:, None, :]) @ v.transpose(-1, -2)
    inv = (v * ev.rsqrt()[:, None, :]) @ v.transpose(-1, -2)
    h = root @ gram @ root
    val, u = torch.linalg.eigh((h + h.transpose(-1, -2)) * .5)
    u = u.flip(-1)
    return (inv @ u).contiguous(), (root @ u).contiguous(), val.flip(-1).clamp_min(0), c


def dct_basis(cov, gram):
    """Activation-aware fixed DCT top-K control (diagonal error approximation)."""
    n = cov.shape[-1]
    j = torch.arange(n, device=cov.device, dtype=cov.dtype)
    d = (torch.cos(math.pi/n * (j[:, None]+.5)*j[None, :]) * math.sqrt(2/n))
    d[:, 0] *= math.sqrt(.5)
    e = d.expand(cov.shape[0], -1, -1)
    score = (e.transpose(-1,-2) @ cov @ e).diagonal(dim1=-2,dim2=-1) * (
        e.transpose(-1,-2) @ gram @ e).diagonal(dim1=-2,dim2=-1)
    ix = score.argsort(dim=-1, descending=True)
    b = e.gather(-1, ix[:,None,:].expand(-1,n,-1)).contiguous()
    return b, b, score.gather(-1, ix).clamp_min(0), None


class CompactProjection(nn.Module):
    """One block encoder, one compact GEMM. No reconstruction in forward."""
    def __init__(self, weight, bias, basis, decoder, k):
        super().__init__()
        m, n = weight.shape
        self.k, self.in_features, self.out_features = k, n, m
        self.blocks = n // TILE
        self.backend = "torch"
        self.basis = nn.Parameter(basis[..., :k].contiguous().to(weight.dtype))
        with torch.no_grad():
            w = weight.float().reshape(m, self.blocks, TILE).transpose(0, 1)
            w = (w @ decoder[..., :k]).transpose(0, 1).reshape(m, self.blocks*k)
        self.weight = nn.Parameter(w.contiguous().to(weight.dtype))
        self.bias = nn.Parameter(bias.detach().clone()) if bias is not None else None

    def forward(self, x):
        # FP32 optimizer weights are cast to the BF16 residual dtype, unlike V14.
        if (self.backend in ("triton", "triton-encode") and not self.training and not torch.is_grad_enabled()
                and x.is_cuda and x.dtype == torch.bfloat16 and x.numel() == self.in_features):
            from .v15_triton import fused_gemv, compact_encode
            if self.backend == "triton":
                return fused_gemv(x, self.basis, self.weight, self.bias)
            return F.linear(compact_encode(x,self.basis),self.weight,self.bias)
        z = x.reshape(-1, self.blocks, TILE).transpose(0, 1)
        z = torch.bmm(z, self.basis.to(x.dtype)).transpose(0, 1).reshape(*x.shape[:-1], -1)
        return F.linear(z, self.weight.to(x.dtype), None if self.bias is None else self.bias.to(x.dtype))


class AdaptiveFFN(nn.Module):
    """Shared gate/up subspace and separate down subspace; learned support as
    continuous rotations of the retained subspace, without hard mask gradients."""
    def __init__(self, old, cov_in, cov_down, k, *, method="learned"):
        super().__init__()
        if k not in (4, 6, 7, 8):
            raise ValueError("supported K: 4, 6, 7 (8 is audit only)")
        self.k, self.method = k, method
        self.act_fn = old.act_fn
        gu = torch.cat((old.gate_proj.weight.detach(), old.up_proj.weight.detach()), 0)
        if old.gate_proj.bias is not None or old.up_proj.bias is not None:
            raise ValueError("V15 expects bias-free Qwen gate/up")
        init = learned_basis if method == "learned" else dct_basis
        e, d, scores, _ = init(cov_in, block_gram(gu))
        self.gate_up = CompactProjection(gu, None, e, d, k)
        e2, d2, scores2, _ = init(cov_down, block_gram(old.down_proj.weight))
        self.down = CompactProjection(old.down_proj.weight.detach(), old.down_proj.bias, e2, d2, k)
        self.initial_retention = {
            "gate_up": float(scores[:, :k].sum()/scores.sum().clamp_min(1e-12)),
            "down": float(scores2[:, :k].sum()/scores2.sum().clamp_min(1e-12))}
        self.intermediate_size = old.gate_proj.out_features

    def forward(self, x):
        gate, up = self.gate_up(x).split(self.intermediate_size, dim=-1)
        return self.down(self.act_fn(gate) * up)

    def set_backend(self, value):
        self.gate_up.backend = self.down.backend = value

    @property
    def backend(self):
        return self.gate_up.backend


def schedule(step, total, start=1e-3, end=5e-5):
    """Log-linear learning-rate annealing; exact endpoints for >=2 steps."""
    if total < 1 or not 0 <= step < total or not 0 < end <= start:
        raise ValueError("invalid learning-rate schedule")
    return end if total == 1 or step == total-1 else start * (end/start)**(step/(total-1))


def count_params(module):
    return sum(p.numel() for p in module.parameters())


def basis_penalty(module, initial):
    # Anchor the trainable subspace against poorly conditioned basis drift.
    return sum((p.float()-initial[n]).square().mean() / initial[n].square().mean().clamp_min(1e-8)
               for n,p in module.named_parameters() if n.endswith(".basis"))
