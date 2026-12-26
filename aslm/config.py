from dataclasses import dataclass

VARIANTS = ("dense", "spectral", "adaptive", "native", "progressive")
PRESETS = {
    "tiny": (64, 4, 2),
    "small": (256, 4, 6),
    "medium": (512, 8, 8),
    "large": (768, 12, 12),
}


@dataclass
class Config:
    vocab_size: int = 258
    d_model: int = 256
    heads: int = 4
    layers: int = 6
    context: int = 256
    ff_mult: int = 4
    variant: str = "dense"
    tile: int = 8
    k: int = 16
    max_k: int = 32
    horizon: int = 4

    def __post_init__(self):
        if self.variant not in VARIANTS:
            raise ValueError(f"Unknown variant {self.variant}")
        if min(self.vocab_size, self.d_model, self.heads, self.layers,
               self.context, self.ff_mult, self.tile, self.horizon) <= 0:
            raise ValueError("config dimensions must be positive")
        if self.d_model % self.heads or (self.d_model // self.heads) % self.tile:
            raise ValueError("head dimension must be divisible by tile")
        if not 1 <= self.k <= self.max_k <= self.tile ** 2:
            raise ValueError("require 1 <= k <= max_k <= tile**2")

    @property
    def native(self):
        return self.variant in ("native", "progressive")

    @property
    def capacity(self):
        return self.max_k if self.variant == "progressive" else self.k
