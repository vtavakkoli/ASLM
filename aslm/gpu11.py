"""Triton selected-frequency gather/DCT, decode matvec and recurrent delta step."""
try:
    import triton
    import triton.language as tl
except ImportError:
    triton=None


if triton is not None:
    @triton.jit
    def _select(X,I,D,Y,N:tl.constexpr,NC:tl.constexpr,C:tl.constexpr,
                SPEC:tl.constexpr,B:tl.constexpr):
        t=tl.program_id(0)
        j=tl.program_id(1)*B+tl.arange(0,B)
        if SPEC:
            idx=tl.load(I+j,j<NC,other=0)
            z=tl.load(X+t*N+idx,j<NC,other=0)
        else:
            lane=tl.arange(0,8)
            x=tl.load(X+t*N+(j//C)[:,None]*8+lane[None,:],j[:,None]<NC,other=0).to(tl.float32)
            d=tl.load(D+j[:,None]*8+lane[None,:],j[:,None]<NC,other=0).to(tl.float32)
            z=tl.sum(x*d,1)
        tl.store(Y+t*NC+j,z,j<NC)

    @triton.jit
    def _fused(X,I,D,W,Y,NC:tl.constexpr,M:tl.constexpr,C:tl.constexpr,
               SPEC:tl.constexpr,BM:tl.constexpr,BC:tl.constexpr):
        # One token only; selected input computed inside each output-row block.
        r=tl.program_id(0)*BM+tl.arange(0,BM)
        l=tl.arange(0,BC)
        acc=tl.full((BM,BC),0,tl.float32)
        for start in range(tl.cdiv(NC,BC)):
            j=start*BC+l
            if SPEC:
                idx=tl.load(I+j,j<NC,other=0)
                z=tl.load(X+idx,j<NC,other=0).to(tl.float32)
            else:
                p=tl.arange(0,8)
                x=tl.load(X+(j//C)[:,None]*8+p[None,:],j[:,None]<NC,other=0).to(tl.float32)
                d=tl.load(D+j[:,None]*8+p[None,:],j[:,None]<NC,other=0).to(tl.float32)
                z=tl.sum(x*d,1)
                # Same activation rounding as the separate selected GEMM path.
                z=z.to(W.dtype.element_ty).to(tl.float32)
            w=tl.load(W+r[:,None]*NC+j[None,:],(r[:,None]<M)&(j[None,:]<NC),other=0).to(tl.float32)
            acc+=w*z[None,:]
        tl.store(Y+r,tl.sum(acc,1),r<M)

    @triton.jit
    def _delta(Q,K,V,BETA,DECAY,S,OUT,NEXT,R:tl.constexpr,P:tl.constexpr):
        h=tl.program_id(0)
        a=tl.arange(0,P)
        mask=(a[:,None]<R)&(a[None,:]<R)
        q=tl.load(Q+h*R+a,a<R,other=0).to(tl.float32)
        k=tl.load(K+h*R+a,a<R,other=0).to(tl.float32)
        v=tl.load(V+h*R+a,a<R,other=0).to(tl.float32)
        decay=tl.load(DECAY+h).to(tl.float32)
        beta=tl.load(BETA+h).to(tl.float32)
        pos=h*R*R+a[:,None]*R+a[None,:]
        s=tl.load(S+pos,mask,other=0).to(tl.float32)*decay
        error=beta*(v-tl.sum(k[:,None]*s,0))
        s+=k[:,None]*error[None,:]
        out=tl.sum(q[:,None]*s,0)
        tl.store(NEXT+pos,s,mask)
        tl.store(OUT+h*R+a,out,a<R)


def require():
    if triton is None:
        raise RuntimeError("V0.11 CUDA kernels require Triton")


def selected(x,idx,basis,tiles,c,spectral):
    import torch
    require()
    x=x.contiguous().reshape(-1,tiles*8);nc=tiles*c
    y=torch.empty((len(x),nc),device=x.device,dtype=x.dtype)
    _select[(len(x),triton.cdiv(nc,64))](x,idx,basis,y,tiles*8,nc,c,spectral,64, num_warps=4)
    return y


def fused_matvec(x,idx,basis,w,tiles,c,spectral):
    import torch
    require()
    if x.numel()!=tiles*8:
        raise ValueError("fused matvec is a single-token kernel")
    x=x.contiguous()
    out=torch.empty((1,w.shape[0]),device=x.device,dtype=w.dtype)
    _fused[(triton.cdiv(w.shape[0],4),)](x,idx,basis,w,out,tiles*c,w.shape[0],c,spectral,4,128,num_warps=4)
    return out


def delta_step(q,k,v,beta,decay,state):
    import torch
    require()
    r=q.shape[-1]
    q,k,v,beta,decay,state=[x.contiguous() for x in (q,k,v,beta,decay,state)]
    out=torch.empty_like(q,dtype=torch.float32)
    new=torch.empty_like(state,dtype=torch.float32)
    _delta[(q.numel()//r,)](q,k,v,beta,decay,state,out,new,r,triton.next_power_of_2(r),num_warps=4)
    return out,new
