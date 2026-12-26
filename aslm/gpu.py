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

# V0.8: read packed tiles directly. No global sparse-row/column expansion.
# One program computes one output spectral coordinate for one token.
if triton is not None:
    @triton.jit
    def _tile_mv(X, IND, VAL, OFF, SCALE, Y,
                 N: tl.constexpr, M: tl.constexpr, NI: tl.constexpr,
                 TILE: tl.constexpr, K: tl.constexpr, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        token = tl.program_id(1)
        ob = row // TILE
        r = row % TILE
        lane = tl.arange(0, BLOCK)
        ib = lane // TILE
        slot = lane % TILE
        valid = ib < NI
        block_id = ob * NI + ib
        off = block_id * (TILE + 1) + r
        lo = tl.load(OFF + off, valid, other=0).to(tl.int32)
        hi = tl.load(OFF + off + 1, valid, other=0).to(tl.int32)
        active = valid & (slot < hi - lo)
        pos = block_id * K + lo + slot
        local = tl.load(IND + pos, active, other=0).to(tl.int32) % TILE
        v = tl.load(VAL + pos, active, other=0).to(tl.float32)
        scale = tl.load(SCALE + block_id, valid, other=0).to(tl.float32)
        x = tl.load(X + token * N + ib * TILE + local, active, other=0).to(tl.float32)
        tl.store(Y + token * M + row, tl.sum(v * scale * x, 0))


def tile_mm(x, indices, values, offsets, scales, tile, out_features):
    """Native tile-index execution: persistent bytes are the input codec itself."""
    if triton is None or not x.is_cuda:
        raise RuntimeError("native tile backend requires CUDA and Triton")
    import torch
    x = x.contiguous()
    out = torch.empty((x.shape[0], out_features), device=x.device, dtype=torch.float32)
    if x.shape[0]:
        block = triton.next_power_of_2(x.shape[1])
        _tile_mv[(out_features, x.shape[0])](x, indices.contiguous(), values.contiguous(),
            offsets.contiguous(), scales.contiguous(), out, x.shape[1], out_features,
            x.shape[1]//tile, tile, values.shape[-1], block, num_warps=4 if block<=2048 else 8)
    return out
