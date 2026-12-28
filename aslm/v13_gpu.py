"""Experimental native GPU engines. No weights are retrained or reconstructed."""
import time
import torch
from torch import nn
from torch.nn import functional as F
from .v10 import CompactLinear
from .v11_delta import DeltaSpectralLM


class PackedNative(nn.Module):
    """Precompute full-tier selection once; retain compact tensor-core GEMM."""
    def __init__(self,src):
        super().__init__()
        if not src.frozen or src._active!=src.c:raise ValueError("full frozen tier required")
        self.n,self.m,self.ni,self.c=src.n,src.m,src.ni,src.c
        self.spectral=src.input_spectral
        _,w,idx,b=src.prepare()
        self.register_buffer("weight",w.detach().contiguous())
        self.register_buffer("index",idx.contiguous())
        self.register_buffer("basis",None if self.spectral else b.contiguous())
        self.register_buffer("bias",None if src.bias is None else src.bias.detach())

    def forward(self,x):
        if self.spectral:z=x.reshape(-1,self.n).index_select(-1,self.index).to(self.weight.dtype)
        else:
            z=x.reshape(-1,self.ni,8).to(self.weight.dtype)
            z=torch.bmm(z.transpose(0,1),self.basis).transpose(0,1).reshape(-1,self.ni*self.c)
        y=F.linear(z,self.weight).reshape(*x.shape[:-1],self.m).to(x.dtype)
        return y if self.bias is None else y+self.bias.to(y.dtype)


class GroupedNative(nn.Module):
    """One gather + batched GEMM across independent compatible supports."""
    def __init__(self,srcs):
        super().__init__()
        if not all(isinstance(s,CompactLinear) and s.frozen and s._active==s.c and
                   s.input_spectral and s.bias is None for s in srcs):
            raise ValueError("ineligible grouped projections")
        self.n,self.m=srcs[0].n,srcs[0].m
        if any((s.n,s.m,s.c)!=(self.n,self.m,srcs[0].c) for s in srcs):
            raise ValueError("different projection shapes")
        banks=[s.prepare() for s in srcs]
        self.g=len(srcs);self.k=banks[0][1].shape[-1]
        self.register_buffer("index",torch.cat([v[2] for v in banks]).contiguous())
        self.register_buffer("weight_t",torch.stack([v[1].T.contiguous() for v in banks]))
    def forward(self,x):
        z=x.reshape(-1,self.n).index_select(-1,self.index).to(self.weight_t.dtype)
        z=z.reshape(-1,self.g,self.k).transpose(0,1)
        y=torch.bmm(z,self.weight_t).to(x.dtype)
        return tuple(v.reshape(*x.shape[:-1],self.m) for v in y.unbind(0))


@torch.inference_mode()
def apply_engine(model,engine):
    if engine in ("reference","graph"):return {"engine":engine}
    if not isinstance(model,DeltaSpectralLM):raise ValueError("native hybrid required")
    if engine=="triton":
        model.delta_backend("triton")
        return {"engine":engine,"delta_state":"existing Triton single-token recurrence"}
    if engine=="int8":
        from .v11_ops import optimize
        p=next(model.parameters())
        audit=optimize(model,"int8","delta-spectral",str(p.device),p.dtype)
        if audit["failures"]:raise RuntimeError("INT8 operator audit failed")
        return audit
    if engine not in ("packed","grouped"):raise ValueError("unknown engine")
    groups=0;packed=0;checks=0
    p=next(model.parameters())
    def audit(old,new,n):
        nonlocal checks
        for t in (1,4):
            x=torch.randn(1,t,n,device=p.device,dtype=p.dtype)
            a,b=old(x),new(x)
            if not isinstance(a,tuple):a,b=(a,),(b,)
            tol=(.04,.025) if p.dtype==torch.bfloat16 else (2e-4,2e-5)
            if not all(torch.isfinite(y).all() and torch.allclose(x,y,rtol=tol[0],atol=tol[1]) for x,y in zip(a,b)):
                raise RuntimeError("native grouped/packed operator audit failed")
            checks+=len(a)
    def group(parent,names,attr):
        nonlocal groups
        srcs=[getattr(parent,n) for n in names]
        if not all(isinstance(s,CompactLinear) and s.input_spectral and s.bias is None for s in srcs):return
        if len({(s.n,s.m,s.c) for s in srcs})!=1:return
        new=GroupedNative(srcs)
        audit(lambda x:tuple(s(x) for s in srcs),new,srcs[0].n)
        setattr(parent,attr,new)
        for n in names:setattr(parent,n,None)
        groups+=1
    if engine=="grouped":
        for block in model.blocks:
            if block.global_attention:group(block.mixer,("k_proj","v_proj"),"kv_group")
            else:group(block.mixer,("q_proj","k_proj","v_proj"),"qkv_group")
            group(block.mlp,("gate_proj","up_proj"),"gate_up_group")
    for name,src in list(model.named_modules()):
        if not isinstance(src,CompactLinear):continue
        new=PackedNative(src);audit(src,new,src.n)
        parent,leaf=name.rsplit(".",1)
        setattr(model.get_submodule(parent),leaf,new);packed+=1
    if not packed and not groups:raise ValueError("no eligible compact projections")
    return {"engine":engine,"packed_layers":packed,"grouped_projection_sets":groups,"operator_checks":checks}


class GraphDecoder:
    """Static one-token KV/delta buffers; eager prefill, captured recurrent decode.

    Padding the attention cache can change floating-point reduction order. The
    caller must test token exactness; a successful capture is not a speed claim.
    """
    def __init__(self,model,capacity):
        if not isinstance(model,DeltaSpectralLM):raise ValueError("native hybrid required")
        self.model=model;self.capacity=capacity;self.graph=None;self.capture_seconds=0.
        self.states=None

    def _allocate(self,past,token):
        self.pos=torch.zeros(1,device=token.device,dtype=torch.long)
        self.token=torch.empty_like(token)
        self.positions=torch.arange(self.capacity,device=token.device)
        self.states=[]
        for s in past.states:
            if isinstance(s,tuple):
                self.states.append(tuple(x.new_zeros((*x.shape[:-2],self.capacity,x.shape[-1])) for x in s))
            else:self.states.append(torch.empty_like(s))

    def _reset(self,past,token):
        self.pos.fill_(past.position);self.token.copy_(token)
        for dst,src in zip(self.states,past.states):
            if isinstance(dst,tuple):
                for a,b in zip(dst,src):
                    a.zero_();a[:,:,:past.position].copy_(b)
            else:dst.copy_(src)

    def _step(self):
        x=self.model.embed(self.token)
        for block,state in zip(self.model.blocks,self.states):
            m=block.mixer;z=block.norm1(x)
            if block.global_attention:
                def heads(p,h):return p(z).reshape(1,1,h,m.r).transpose(1,2)
                def rope(t):
                    a=self.pos.float()[:,None]*m.inv_frequency.float()[None,:]
                    co,si=a.cos().to(t.dtype),a.sin().to(t.dtype)
                    u,v=t[...,::2],t[...,1::2]
                    return torch.stack((u*co-v*si,u*si+v*co),-1).flatten(-2)
                q=rope(heads(m.q_proj,m.h));k=rope(heads(m.k_proj,m.kvh));v=heads(m.v_proj,m.kvh)
                state[0].index_copy_(2,self.pos,k);state[1].index_copy_(2,self.pos,v)
                kq,vq=(t.repeat_interleave(m.h//m.kvh,dim=1) for t in state)
                y=F.scaled_dot_product_attention(q,kq,vq,attn_mask=self.positions[None,:]<=self.pos[:,None])
                y=m.o_proj(y.transpose(1,2).reshape(1,1,-1))
            else:
                y,new=m(z,state);state.copy_(new)
            x=x+y;z=block.norm2(x)
            x=x+block.mlp.down_proj(F.silu(block.mlp.gate_proj(z))*block.mlp.up_proj(z))
        self.token.copy_(F.linear(self.model.norm(x),self.model.embed.weight)[:,-1].argmax(-1,keepdim=True))
        self.pos.add_(1)

    @torch.inference_mode()
    def generate(self,prompt,nt,*,capture=True):
        if prompt.shape[0]!=1 or nt<1 or prompt.shape[1]+nt>self.capacity:raise ValueError("static context capacity exceeded")
        if capture and not prompt.is_cuda:raise ValueError("graph requires CUDA")
        out=self.model(prompt,use_cache=True,logits_to_keep=1)
        first=out.logits[:,-1].argmax(-1,keepdim=True)
        if nt==1:return first
        if self.states is None:self._allocate(out.past_key_values,first)
        if capture and self.graph is None:
            start=time.perf_counter();torch.cuda.synchronize(prompt.device)
            stream=torch.cuda.Stream(device=prompt.device)
            stream.wait_stream(torch.cuda.current_stream(prompt.device))
            with torch.cuda.stream(stream):
                for _ in range(2):
                    self._reset(out.past_key_values,first);self._step()
            torch.cuda.current_stream(prompt.device).wait_stream(stream)
            torch.cuda.synchronize(prompt.device)
            self._reset(out.past_key_values,first)
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.device(prompt.device),torch.cuda.graph(graph):self._step()
            self.graph=graph;torch.cuda.synchronize(prompt.device)
            self.capture_seconds=time.perf_counter()-start
        self._reset(out.past_key_values,first);tokens=[first]
        for _ in range(nt-1):
            if capture:self.graph.replay()
            else:self._step()
            tokens.append(self.token.clone())
        return torch.cat(tokens,1)
