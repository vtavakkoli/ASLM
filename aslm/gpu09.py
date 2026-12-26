"""Experimental regular-column spectral CUDA kernels (no reconstructed weights).

The packed projection combines INT8 dequantization or BF16 coefficient loads,
spectral matvec, FP32 accumulation and optional inverse DCT. A separate input
transform produces BF16 or FP32 coordinates. No integer tensor-core claim.
"""
try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None

if triton is not None:
    @triton.jit
    def _dct(X, D, Z, N: tl.constexpr):
        t = tl.program_id(0)
        b = tl.program_id(1)
        j = tl.arange(0, 8)
        x = tl.load(X + t * N + b * 8 + j).to(tl.float32)
        d = tl.load(D + j[:, None] * 8 + j[None, :])
        y = tl.sum(d * x[None, :], 1)
        tl.store(Z + t * N + b * 8 + j, y)

    @triton.jit
    def _columns(X, INDEX, CODE, SCALE, D, BUDGET, Y,
                 N: tl.constexpr, M: tl.constexpr, NI: tl.constexpr,
                 C: tl.constexpr, CHUNK: tl.constexpr, B: tl.constexpr,
                 PROGRESSIVE: tl.constexpr, INVERSE: tl.constexpr):
        ob = tl.program_id(0)
        t = tl.program_id(1)
        r = tl.arange(0, 8)
        lane = tl.arange(0, B)
        ib = lane // CHUNK
        slot = lane % CHUNK
        valid = ib < NI
        tile = ob * NI + ib
        scale = tl.load(SCALE + tile, valid, other=0).to(tl.float32)
        acc = tl.full((8, B), 0, tl.float32)
        if PROGRESSIVE:
            budget = tl.load(BUDGET + t).to(tl.int32)
        else:
            budget = C
        # The progressive loop really skips coefficient groups; it is not just
        # masking a fixed full-sized matvec. Each rank chunk shares the x loads.
        for base in range(0, budget, CHUNK):
            rank = base + slot
            active = valid & (rank < budget) & (rank < C)
            col = tl.load(INDEX + tile * C + rank, active, other=0).to(tl.int32)
            x = tl.load(X + t * N + ib * 8 + col, active, other=0).to(tl.float32)
            pos = (tile[None, :] * 8 + r[:, None]) * C + rank[None, :]
            q = tl.load(CODE + pos, active[None, :], other=0).to(tl.float32)
            acc += q * (scale * x)[None, :]
        v = tl.sum(acc, 1)
        if INVERSE:
            d = tl.load(D + r[None, :] * 8 + r[:, None])
            v = tl.sum(d * v[None, :], 1)
        tl.store(Y + t * M + ob * 8 + r, v)


def available():
    return triton is not None


def dct8(x, basis, dtype):
    import torch
    if not available() or not x.is_cuda:
        raise RuntimeError("DCT kernel requires CUDA and Triton")
    x = x.contiguous()
    z = torch.empty_like(x, dtype=dtype)
    if x.shape[0]:
        _dct[(x.shape[0], x.shape[1] // 8)](x, basis.contiguous(), z, x.shape[1], num_warps=1)
    return z


def columns_mm(z, indices, codes, scales, basis, output_features, inverse, budget=None):
    import torch
    if not available() or not z.is_cuda:
        raise RuntimeError("column kernel requires CUDA and Triton")
    z = z.contiguous()
    c = indices.shape[-1]
    ni = z.shape[1] // 8
    # Power of two chunk is required for regular lane layout. With fixed
    # inference a single padded chunk covers all retained columns.
    chunk = 2 if budget is not None else triton.next_power_of_2(c)
    block = triton.next_power_of_2(ni * chunk)
    out = torch.empty((z.shape[0], output_features), device=z.device, dtype=torch.float32)
    if z.shape[0]:
        _columns[(output_features // 8, z.shape[0])](
            z, indices.contiguous(), codes.contiguous(), scales.contiguous(), basis.contiguous(),
            budget.contiguous() if budget is not None else indices, out,
            z.shape[1], output_features, ni, c, chunk, block, budget is not None, inverse,
            num_warps=4 if block<=512 else 8)
    return out
