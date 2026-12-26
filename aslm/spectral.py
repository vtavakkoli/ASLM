"""Per-tile sparse DCT coefficients, trainable routing and packed inference."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from .math import dct_rows, tiers
from . import gpu


def transform(x, basis):
    return F.linear(x.reshape(*x.shape[:-1], -1, basis.shape[0]).float(),
                    basis).flatten(-2)


class SpectralLinear(nn.Module):
    def __init__(self, n, m, tile=8, k=16, max_k=None, adaptive=False, native=False, source_weight=None):
        super().__init__()
        if n % tile or m % tile:
            raise ValueError("layer dimensions must be multiples of tile")
        self.n, self.m, self.tile = n, m, tile
        self.ni, self.no = n // tile, m // tile
        self.k, self.capacity = k, max_k or k
        self.adaptive, self.native = adaptive, native
        device = source_weight.device if source_weight is not None else None
        self.register_buffer("basis", torch.tensor(dct_rows(tile), dtype=torch.float32, device=device))
        if source_weight is None:
            w = torch.empty(m, n)
            nn.init.kaiming_uniform_(w, a=math.sqrt(5))
        else:
            if tuple(source_weight.shape) != (m, n):
                raise ValueError("source weight shape mismatch")
            w = source_weight.detach().float()
        s = w.reshape(self.no, tile, self.ni, tile).permute(0, 2, 1, 3)
        s = (self.basis @ s @ self.basis.T).flatten(-2)
        idx = s.abs().topk(self.capacity, dim=-1).indices
        if adaptive:
            self.coeff = nn.Parameter(s)
            self.scores = nn.Parameter(s.abs().clone())
        else:
            self.coeff = nn.Parameter(s.gather(-1, idx))
            self.register_buffer("indices", idx)
        self.frozen = False
        self.backend = "coo"
        self.epsilon = None
        self.train_k = self.capacity
        self._cache = {}
        self.stats = {}

    def _apply(self, fn, recurse=True):
        self._cache.clear()
        return super()._apply(fn, recurse)

    def _matrix(self, s):
        return s.reshape(self.no, self.ni, self.tile, self.tile).permute(
            0, 2, 1, 3).reshape(self.m, self.n)

    def active_spectrum(self, count):
        """Straight-through support: dense spectral training, hard sparse forward."""
        if self.adaptive:
            idx = self.scores.topk(count, dim=-1).indices
            mask = torch.zeros_like(self.coeff).scatter_(-1, idx, 1.)
            soft = torch.sigmoid(self.scores * 8.)
            # Give both excluded coefficients and scores a surrogate gradient.
            hard = self.coeff * mask
            proxy = self.coeff * soft
            return hard.detach() + (proxy - proxy.detach())
        idx = self.indices[..., :count]
        return torch.zeros((*idx.shape[:-1], self.tile ** 2),
                           device=idx.device, dtype=self.coeff.dtype).scatter(
                               -1, idx, self.coeff[..., :count])

    @torch.no_grad()
    def freeze(self, backend="auto", epsilon=None, quantize=True):
        if self.frozen:
            raise RuntimeError("already frozen")
        if backend not in ("auto", "coo", "csr", "triton"):
            raise ValueError("invalid backend")
        if epsilon is not None and epsilon < 0:
            raise ValueError("epsilon must be nonnegative")
        if backend == "triton" and (not quantize or not gpu.available() or not self.coeff.is_cuda):
            raise RuntimeError("Triton backend requires CUDA, Triton and int8")
        if self.adaptive:
            idx = self.scores.topk(self.capacity, dim=-1).indices
            values = self.coeff.gather(-1, idx)
        else:
            idx, values = self.indices, self.coeff
        values = values.float()
        # One scale per tile, shared by every progressive tier.
        scale = values.abs().amax(-1).clamp_min(1e-12) / 127 if quantize else torch.ones_like(values[..., 0])
        code = (values / scale[..., None]).round().clamp(-127, 127).to(torch.int8) if quantize else values
        self.register_buffer("packed_indices", idx.to(torch.int16))
        self.register_buffer("packed_values", code)
        self.register_buffer("scales", scale)
        if hasattr(self, "scores"):
            del self.scores
        if hasattr(self, "indices"):
            del self.indices
        del self.coeff
        self.frozen = True
        self.backend = ("triton" if quantize and self.scales.is_cuda and gpu.available() else "coo") if backend == "auto" else backend
        self.epsilon = epsilon
        # The local bound uses the actual stored (dequantized) full-tier coefficients.
        deq = code.float() * scale[..., None]
        for t in tiers(self.k, self.capacity):
            self.register_buffer(f"tail_{t}", deq[..., t:].square().sum(-1).sqrt())
        return self

    def _packed(self, count):
        key = (self.backend, count)
        if key in self._cache:
            return self._cache[key]
        b = self.tile
        i = self.packed_indices[..., :count].long()
        r = torch.arange(self.no, device=i.device)[:, None, None] * b + i // b
        c = torch.arange(self.ni, device=i.device)[None, :, None] * b + i % b
        order = (r * self.n + c).flatten().argsort()
        row, col = r.flatten()[order], c.flatten()[order]
        val = self.packed_values[..., :count].flatten()[order]
        if self.backend == "triton":
            ptr = torch.cat((row.new_zeros(1), torch.bincount(row, minlength=self.m).cumsum(0))).int()
            result = (ptr, col.int(), val)
        else:
            val = val.float() * self.scales[row // b, col // b]
            sparse = torch.sparse_coo_tensor(torch.stack((row, col)), val,
                                             (self.m, self.n)).coalesce()
            result = sparse.to_sparse_csr() if self.backend == "csr" else sparse
        self._cache[key] = result
        return result

    def _compute(self, z, count):
        p = self._packed(count)
        if self.backend == "triton":
            return gpu.packed_mm(z, *p, self.scales, self.tile, self.m)
        return torch.sparse.mm(p, z.T.contiguous()).T

    def bounds(self, z, count):
        norms = z.reshape(-1, self.ni, self.tile).norm(dim=-1)
        return (norms @ getattr(self, f"tail_{count}").T).norm(dim=-1)

    def forward(self, x):
        original = x.shape
        z = x.reshape(-1, self.n).float()
        if not self.native:
            z = transform(z, self.basis)
        if not self.frozen:
            y = F.linear(z, self._matrix(self.active_spectrum(self.train_k)).float())
        elif self.epsilon is None or self.capacity == self.k:
            y = self._compute(z, self.capacity)
        else:
            y = z.new_zeros(z.shape[0], self.m)
            pending = torch.ones(z.shape[0], dtype=torch.bool, device=z.device)
            for count in tiers(self.k, self.capacity):
                bound = self.bounds(z, count)
                choose = pending & (bound <= self.epsilon) if count < self.capacity else pending
                rows = choose.nonzero().flatten()
                if rows.numel():
                    y.index_copy_(0, rows, self._compute(z.index_select(0, rows), count))
                    self.stats[count] = self.stats.get(count, 0) + rows.numel()
                pending = pending & ~choose
        if not self.native:
            y = transform(y, self.basis.T)
        return y.reshape(*original[:-1], self.m).to(x.dtype)

    def runtime_bytes(self):
        stored = sum(t.numel() * t.element_size() for t in self.buffers())
        cached = 0
        for p in self._cache.values():
            if isinstance(p, tuple):
                cached += sum(t.numel() * t.element_size() for t in p)
            else:
                tensors = (p.indices(), p.values()) if p.layout == torch.sparse_coo else (p.crow_indices(), p.col_indices(), p.values())
                cached += sum(t.numel() * t.element_size() for t in tensors)
        return {"stored_bytes": stored, "expanded_cache_bytes": cached}
