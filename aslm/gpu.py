"""Direct packed int8 spectral sparse matvec; output stays in coefficient space."""
try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None

if triton is not None:
    @triton.jit
    def _packed_mv(X, PTR, COL, VAL, SCALE, Y,
                   N: tl.constexpr, M: tl.constexpr,
                   NI: tl.constexpr, TILE: tl.constexpr, BLOCK: tl.constexpr):
        r = tl.program_id(0)
        t = tl.program_id(1)
        lo = tl.load(PTR + r)
        hi = tl.load(PTR + r + 1)
        lane = tl.arange(0, BLOCK)
        acc = tl.full((BLOCK,), 0, tl.float32)
        for base in range(lo, hi, BLOCK):
            p = base + lane
            c = tl.load(COL + p, p < hi, other=0)
            q = tl.load(VAL + p, p < hi, other=0).to(tl.float32)
            s = tl.load(SCALE + (r // TILE) * NI + c // TILE)
            x = tl.load(X + t * N + c, p < hi, other=0).to(tl.float32)
            acc += q * s * x
        tl.store(Y + t * M + r, tl.sum(acc, 0))


def available():
    return triton is not None


def packed_mm(x, ptr, col, val, scale, tile, out_features):
    if triton is None or not x.is_cuda:
        raise RuntimeError("packed kernel requires CUDA and Triton")
    import torch
    x = x.contiguous()
    out = torch.empty((x.shape[0], out_features), device=x.device, dtype=torch.float32)
    if x.shape[0]:
        _packed_mv[(out_features, x.shape[0])](
            x, ptr, col, val, scale.contiguous(), out, x.shape[1], out_features,
            x.shape[1] // tile, tile, 128, num_warps=4)
    return out
