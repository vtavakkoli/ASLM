import torch
from torch import nn
from torch.nn import functional as F
from .config import Config
from .math import dct_rows
from .spectral import SpectralLinear, transform


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d = cfg.d_model
        self.heads = cfg.heads
        self.norm1, self.norm2 = nn.RMSNorm(d), nn.RMSNorm(d)

        def linear(n, m):
            if cfg.variant == "dense":
                return nn.Linear(n, m, bias=False)
            return SpectralLinear(n, m, cfg.tile, cfg.k, cfg.capacity,
                                  adaptive=cfg.variant != "spectral", native=cfg.native)
        self.q, self.k, self.v, self.o = [linear(d, d) for _ in range(4)]
        self.gate, self.up = [linear(d, d * cfg.ff_mult) for _ in range(2)]
        self.down = linear(d * cfg.ff_mult, d)

    def forward(self, x, past=None):
        b, t, d = x.shape
        h = self.norm1(x)
        def heads(y):
            return y.reshape(b, t, self.heads, d // self.heads).transpose(1, 2)
        q, k, v = heads(self.q(h)), heads(self.k(h)), heads(self.v(h))
        p = 0 if past is None else past[0].shape[-2]
        if past is not None:
            k = torch.cat((past[0], k), -2)
            v = torch.cat((past[1], v), -2)
        mask = None
        if p and t > 1:
            mask = torch.arange(t, device=x.device)[:, None] + p >= torch.arange(p+t, device=x.device)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask,
                                            is_causal=(p == 0))
        x = x + self.o(y.transpose(1, 2).reshape(b, t, d))
        h = self.norm2(x)
        x = x + self.down(F.silu(self.gate(h)) * self.up(h))
        return x, (k, v)


class ASLM(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.embedding = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.position = nn.Embedding(cfg.context, cfg.d_model)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.layers))
        self.norm = nn.RMSNorm(cfg.d_model)
        self.future = nn.ModuleList(nn.Linear(cfg.d_model, cfg.d_model, bias=False)
                                    for _ in range(cfg.horizon - 1))
        self.register_buffer("basis", torch.tensor(dct_rows(cfg.tile), dtype=torch.float32))
        nn.init.normal_(self.embedding.weight, std=.02)
        nn.init.normal_(self.position.weight, std=.02)

    def forward(self, ids, cache=None, last_only=False):
        p = 0 if cache is None else cache[0][0].shape[-2]
        if ids.ndim != 2 or not ids.shape[1] or p + ids.shape[1] > self.cfg.context:
            raise ValueError("invalid sequence length or context overflow")
        x = self.embedding(ids) + self.position(torch.arange(p, p+ids.shape[1], device=ids.device))
        if self.cfg.native:
            x = transform(x, self.basis).to(x.dtype)
        new = []
        for i, block in enumerate(self.blocks):
            x, kv = block(x, None if cache is None else cache[i])
            new.append(kv)
        if last_only:
            x = x[:, -1:]
        x = self.norm(x)
        if self.cfg.native:
            x = transform(x, self.basis.T).to(x.dtype)
        return F.linear(x, self.embedding.weight), x, tuple(new)

    def future_logits(self, h):
        return [F.linear(layer(h), self.embedding.weight) for layer in self.future]

    def spectral_layers(self):
        return [m for m in self.modules() if isinstance(m, SpectralLinear)]

    def set_tier(self, low=False):
        for m in self.spectral_layers():
            m.train_k = m.k if low else m.capacity

    def freeze(self, backend="auto", epsilon=None, quantize=True):
        self.eval()
        for m in self.spectral_layers():
            m.freeze(backend, epsilon if self.cfg.variant == "progressive" else None, quantize)
        return self


def crop_cache(cache, length):
    """Attention-only KV cache: no replay or mutable recurrent state."""
    # Materialize truncated slices so rejected suffix allocations are released.
    return tuple((k[..., :length, :].contiguous(), v[..., :length, :].contiguous()) for k, v in cache)
