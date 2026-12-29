"""Experimental single-token BF16 fused transform + compact split-K GEMV.

Each workgroup computes selected spectral coordinates in FP32, rounds to BF16
like the reference encoder, and immediately contracts compact weights.
No materialized dense matrix or global transformed-input tensor.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _project(x, e, w, partial, M:tl.constexpr, B:tl.constexpr, K:tl.constexpr,
             RB:tl.constexpr, RM:tl.constexpr):
    rows = tl.program_id(0)*RM + tl.arange(0, RM)
    block = tl.program_id(1)*RB + tl.arange(0, RB)
    j = tl.arange(0, 8)
    f = tl.arange(0, 8)
    a = tl.load(x + block[:,None]*8+j[None,:], block[:,None]<B, other=0).to(tl.float32)
    basis = tl.load(e + (block[:,None,None]*8+j[None,:,None])*K+f[None,None,:],
                    (block[:,None,None]<B)&(f[None,None,:]<K), other=0).to(tl.float32)
    z = tl.sum(a[:,:,None]*basis, 1).to(tl.bfloat16).to(tl.float32)
    wt = tl.load(w + rows[:,None,None]*(B*K)+block[None,:,None]*K+f[None,None,:],
                 (rows[:,None,None]<M)&(block[None,:,None]<B)&(f[None,None,:]<K), other=0).to(tl.float32)
    v = tl.sum(tl.sum(wt*z[None,:,:], 2), 1)
    tl.store(partial+tl.program_id(1)*M+rows, v, rows<M)


@triton.jit
def _reduce(partial, out, bias, M:tl.constexpr, S:tl.constexpr, RS:tl.constexpr,
            HAS_BIAS:tl.constexpr, RM:tl.constexpr):
    r = tl.program_id(0)*RM+tl.arange(0, RM)
    s = tl.arange(0, RS)
    v = tl.load(partial+s[:,None]*M+r[None,:], (s[:,None]<S)&(r[None,:]<M), other=0)
    y = tl.sum(v,0)
    if HAS_BIAS:
        y += tl.load(bias+r,r<M,other=0).to(tl.float32)
    tl.store(out+r,y,r<M)


def fused_gemv(x, basis, weight, bias=None):
    if not (x.is_cuda and x.dtype == basis.dtype == weight.dtype == torch.bfloat16):
        raise ValueError("fused V15 requires CUDA BF16 tensors")
    b, tile, k = basis.shape
    m, n = weight.shape
    if tile != 8 or n != b*k or x.numel()!=b*8:
        raise ValueError("invalid compact GEMV geometry")
    x = x.contiguous()
    rb, rm = 16, 16
    splits = triton.cdiv(b,rb)
    partial = torch.empty((splits,m),device=x.device,dtype=torch.float32)
    out = torch.empty((*x.shape[:-1],m),device=x.device,dtype=x.dtype)
    _project[(triton.cdiv(m,rm),splits)](x,basis,weight,partial,m,b,k,rb,rm,num_warps=4)
    _reduce[(triton.cdiv(m,32),)](partial,out,bias if bias is not None else out,
                                m,splits,triton.next_power_of_2(splits),bias is not None,32,num_warps=4)
    return out


@triton.jit
def _encode(x, e, out, B:tl.constexpr, K:tl.constexpr, RB:tl.constexpr):
    b=tl.program_id(0)*RB+tl.arange(0,RB)
    j=tl.arange(0,8)
    f=tl.arange(0,8)
    v=tl.load(x+b[:,None]*8+j[None,:],b[:,None]<B,other=0).to(tl.float32)
    w=tl.load(e+(b[:,None,None]*8+j[None,:,None])*K+f[None,None,:],
              (b[:,None,None]<B)&(f[None,None,:]<K),other=0).to(tl.float32)
    z=tl.sum(v[:,:,None]*w,1)
    tl.store(out+b[:,None]*K+f[None,:],z,(b[:,None]<B)&(f[None,:]<K))


def compact_encode(x,basis):
    """Single launch to transform and pack one token before cuBLAS BF16 GEMV."""
    b,_,k=basis.shape
    out=torch.empty((*x.shape[:-1],b*k),device=x.device,dtype=x.dtype)
    _encode[(triton.cdiv(b,32),)](x.contiguous(),basis,out,b,k,32,num_warps=4)
    return out
