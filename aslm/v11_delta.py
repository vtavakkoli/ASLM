"""Native Delta–Spectral Hybrid LM: rank-reduced recurrent memory + periodic SDPA.

An independent architecture, trained from scratch. Delta recurrence is solved
in causal chunks during training and uses one fixed-size state per head at
decode. No pretrained conversion, no Qwen implementation dependency.
"""
from dataclasses import dataclass,asdict,replace
import math
from typing import NamedTuple
import torch
from torch import nn
from torch.nn import functional as F
from .v10 import CompactLinear,Recipe10,count,source_config
from .v08 import basis_for
from . import gpu11


@dataclass(frozen=True)
class DeltaConfig:
    vocab_size:int
    dim:int=576
    layers:int=30
    heads:int=9
    kv_heads:int=3
    head_dim:int=64
    ff:int=1536
    delta_rank:int=32
    attention_every:int=4
    chunk:int=32
    k:int=32
    spectral:bool=True
    rope_theta:float=10000.
    direct_init:bool=False
    native_intermediates:bool=False
    def __post_init__(self):
        if min(self.vocab_size,self.layers,self.dim,self.heads,self.kv_heads,self.head_dim,
               self.ff,self.delta_rank,self.attention_every,self.chunk)<1:
            raise ValueError("positive geometry required")
        if self.heads%self.kv_heads or self.head_dim%8 or self.delta_rank%8 or self.dim%8 or self.ff%8:
            raise ValueError("aligned dimensions and divisible KV groups required")
        if self.k not in range(8,65,8) or self.delta_rank>128:
            raise ValueError("unsupported spectral K/delta rank")



class FixedDeltaProjection(CompactLinear):
    """Fixed support stored once; selected DCT and gather also during training."""
    def __init__(self,base,recipe,input_spectral,output_spectral,*,n=None,m=None):
        if base is not None:
            super().__init__(base,recipe)
        else:
            # V0.12 native initialization: never construct and discard a
            # dense spatial weight; initialize the trainable compact bank.
            nn.Module.__init__(self)
            if not n or not m or n%8 or m%8 or recipe.learned:
                raise ValueError("fixed native projection requires aligned geometry")
            self.n,self.m=n,m;self.ni,self.no=n//8,m//8
            self.c=recipe.k//8;self.learned=False;self.temperature=recipe.temperature
            self.register_buffer("basis",basis_for(8,None))
            self.register_buffer("scores",torch.rand(self.ni,8)*.1)
            self.weight=nn.Parameter(torch.empty(m,self.ni*self.c))
            nn.init.normal_(self.weight,std=.02*math.sqrt(8/self.c))
            self.bias=None;self.frozen=False;self._active=self.c;self._cache=None
        self.input_spectral=input_spectral;self.output_spectral=output_spectral
        idx=super().support().detach()
        self.register_buffer("fixed_support",idx.contiguous())
        flat=(idx+torch.arange(self.ni,device=idx.device)[:,None]*8).flatten()
        self.register_buffer("fixed_flat",flat.contiguous())
        self.register_buffer("selected_basis",self.basis[idx].transpose(-1,-2).contiguous())
    def support(self):
        return self.fixed_support
    def train_input(self,x):
        z=x.reshape(-1,self.n)
        if self.input_spectral:return z.index_select(-1,self.fixed_flat)
        return torch.bmm(z.reshape(-1,self.ni,8).float().transpose(0,1),
                         self.selected_basis.float()).transpose(0,1).reshape(-1,self.ni*self.c)
    @torch.no_grad()
    def freeze(self,dtype=torch.float32):
        if self.frozen:return self
        super().freeze(dtype)
        del self.fixed_support;del self.fixed_flat;del self.selected_basis
        return self


def linear(c,n,m,input_spectral=False,output_spectral=False):
    if c.spectral and c.direct_init:
        return FixedDeltaProjection(None,Recipe10(c.k,"all",False,True),input_spectral,output_spectral,n=n,m=m)
    base=nn.Linear(n,m,bias=False)
    nn.init.normal_(base.weight,std=.02)
    if not c.spectral:return base
    return FixedDeltaProjection(base,Recipe10(c.k,"all",False,True),input_spectral,output_spectral)


class Norm(nn.Module):
    def __init__(self,n):
        super().__init__();self.weight=nn.Parameter(torch.ones(n))
    def forward(self,x):
        z=x.float();z=z*torch.rsqrt(z.square().mean(-1,keepdim=True)+1e-6)
        return (z*self.weight.float()).to(x.dtype)


def delta_step_reference(q,k,v,beta,decay,state):
    """All arrays FP32; q,k,v [B,H,R], beta/decay [B,H]."""
    s=decay[...,None,None]*state
    prediction=(k[...,None,:]@s).squeeze(-2)
    err=beta[...,None]*(v-prediction)
    new=s+k[..., :,None]*err[...,None,:]
    return (q[...,None,:]@new).squeeze(-2),new


def delta_scan(q,k,v,beta,decay,state=None,chunk=32):
    """Exact algebraic chunked delta rule, differentiable, no token Python loop.

    For P_i=prod decay, e_i=v_i-P_i k_i^T S_start-
    sum_{j<i}(P_i/P_j) beta_j (k_i^T k_j) e_j. Solve unit-lower
    triangular system, then recover outputs and terminal state.
    """
    if q.ndim!=4 or q.shape!=k.shape or q.shape!=v.shape or beta.shape!=q.shape[:-1] or decay.shape!=beta.shape:
        raise ValueError("invalid delta geometry")
    b,h,t,r=q.shape
    if t<1 or chunk<1:raise ValueError("positive sequence/chunk required")
    with torch.autocast(device_type=q.device.type,enabled=False):
        q,k,v,beta,decay=[x.float() for x in (q,k,v,beta,decay)]
        if state is None:state=q.new_zeros(b,h,r,r)
        else:state=state.float()
        out=[]
        for start in range(0,t,chunk):
            qs,ks,vs=q[:,:,start:start+chunk],k[:,:,start:start+chunk],v[:,:,start:start+chunk]
            bs,ds=beta[:,:,start:start+chunk],decay[:,:,start:start+chunk]
            if qs.shape[-2]==1:
                y,state=delta_step_reference(qs[:,:,0],ks[:,:,0],vs[:,:,0],bs[:,:,0],ds[:,:,0],state)
                out.append(y.unsqueeze(-2));continue
            logp=ds.clamp_min(1e-7).log().cumsum(-1)
            p=logp.exp()
            ratio=(logp[..., :,None]-logp[...,None,:]).clamp(max=0).exp()
            coeff=ratio*bs[...,None,:]
            gram=ks@ks.transpose(-1,-2)
            triangular=(coeff*gram).tril(-1)+torch.eye(qs.shape[-2],device=q.device,dtype=torch.float32)
            rhs=vs-p[...,None]*(ks@state)
            e=torch.linalg.solve_triangular(triangular,rhs,upper=False,unitriangular=True)
            out.append(p[...,None]*(qs@state)+((qs@ks.transpose(-1,-2))*coeff).tril()@e)
            state=p[...,-1,None,None]*state+ks.transpose(-1,-2)@(coeff[...,-1,:,None]*e)
        return torch.cat(out,-2),state


class DeltaMixer(nn.Module):
    def __init__(self,c):
        super().__init__();self.h,self.r,self.chunk=c.heads,c.delta_rank,c.chunk
        d=self.h*self.r
        # The four recurrent projections operate directly on spectral
        # coordinates; no spatial reconstruction of the delta state.
        self.q_proj=linear(c,c.dim,d,True,True)
        self.k_proj=linear(c,c.dim,d,True,True)
        self.v_proj=linear(c,c.dim,d,True,True)
        self.o_proj=linear(c,d,c.dim,True,True)
        self.gates=nn.Linear(c.dim,2*self.h,bias=True)
        nn.init.normal_(self.gates.weight,std=.02);nn.init.zeros_(self.gates.bias)
        self.norm=Norm(self.r)
        self.backend="torch"

    def forward(self,x,cache=None):
        b,t,_=x.shape
        def heads(y):return y.reshape(b,t,self.h,self.r).transpose(1,2)
        q,k,v=map(heads,self.qkv_group(x) if hasattr(self,"qkv_group") else
                  (self.q_proj(x),self.k_proj(x),self.v_proj(x)))
        q=F.normalize(q.float(),dim=-1,eps=1e-6)
        k=F.normalize(k.float(),dim=-1,eps=1e-6)
        beta,decay=self.gates(x).reshape(b,t,2,self.h).float().unbind(2)
        beta=beta.transpose(1,2).sigmoid()
        # Stable positive forgetting, bounded away from zero/one.
        decay=(.90+.099*decay.transpose(1,2).sigmoid())
        if self.backend=="triton" and not self.training and x.is_cuda and t==1:
            if cache is None:cache=q.new_zeros(b,self.h,self.r,self.r)
            y,state=gpu11.delta_step(q[:,:,0],k[:,:,0],v[:,:,0].float(),beta[:,:,0],decay[:,:,0],cache)
            y=y.unsqueeze(-2)
        else:y,state=delta_scan(q,k,v,beta,decay,cache,self.chunk)
        y=self.norm(y.to(x.dtype)).transpose(1,2).reshape(b,t,-1)
        return self.o_proj(y),state


class GlobalMixer(nn.Module):
    def __init__(self,c):
        super().__init__();self.h,self.kvh,self.r=c.heads,c.kv_heads,c.head_dim
        # For a from-scratch native model these are learned attention-head
        # coordinates, not reconstructed pretrained spatial activations.
        self.q_proj=linear(c,c.dim,self.h*self.r,True,c.native_intermediates)
        self.k_proj=linear(c,c.dim,self.kvh*self.r,True,c.native_intermediates)
        self.v_proj=linear(c,c.dim,self.kvh*self.r,True,c.native_intermediates)
        self.o_proj=linear(c,self.h*self.r,c.dim,c.native_intermediates,True)
        self.register_buffer("inv_frequency",c.rope_theta**(-torch.arange(0,self.r,2).float()/self.r),persistent=False)

    def rope(self,x,start):
        angles=torch.arange(start,start+x.shape[-2],device=x.device,dtype=torch.float32)[:,None]*self.inv_frequency.float()[None,:]
        co,si=angles.cos().to(x.dtype),angles.sin().to(x.dtype)
        a,b=x[...,::2],x[...,1::2]
        return torch.stack((a*co-b*si,a*si+b*co),-1).flatten(-2)

    def forward(self,x,cache=None,position=0):
        b,t,_=x.shape
        def heads(y,h):return y.reshape(b,t,h,self.r).transpose(1,2)
        q=self.rope(heads(self.q_proj(x),self.h),position)
        k,v=self.kv_group(x) if hasattr(self,"kv_group") else (self.k_proj(x),self.v_proj(x))
        k=self.rope(heads(k,self.kvh),position);v=heads(v,self.kvh)
        if cache is not None:k=torch.cat((cache[0],k),-2);v=torch.cat((cache[1],v),-2)
        total=k.shape[-2]
        kq=k.repeat_interleave(self.h//self.kvh,dim=1);vq=v.repeat_interleave(self.h//self.kvh,dim=1)
        if position==0:y=F.scaled_dot_product_attention(q,kq,vq,is_causal=True)
        elif t==1:y=F.scaled_dot_product_attention(q,kq,vq)
        else:
            mask=torch.arange(total,device=x.device)[None,:]<=torch.arange(position,position+t,device=x.device)[:,None]
            y=F.scaled_dot_product_attention(q,kq,vq,attn_mask=mask)
        return self.o_proj(y.transpose(1,2).reshape(b,t,-1)),(k,v)


class Block(nn.Module):
    def __init__(self,c,global_attention):
        super().__init__();self.global_attention=global_attention
        # Naming follows projection roles; the architecture itself is independent.
        self.norm1=Norm(c.dim);self.norm2=Norm(c.dim)
        self.mixer=GlobalMixer(c) if global_attention else DeltaMixer(c)
        self.mlp=nn.Module()
        self.mlp.gate_proj=linear(c,c.dim,c.ff,True,c.native_intermediates)
        self.mlp.up_proj=linear(c,c.dim,c.ff,True,c.native_intermediates)
        self.mlp.down_proj=linear(c,c.ff,c.dim,c.native_intermediates,True)
    def forward(self,x,cache,position):
        norm=self.norm1(x)
        v,state=self.mixer(norm,cache,position) if self.global_attention else self.mixer(norm,cache)
        x=x+v
        z=self.norm2(x)
        gate,up=self.mlp.gate_up_group(z) if hasattr(self.mlp,"gate_up_group") else (self.mlp.gate_proj(z),self.mlp.up_proj(z))
        return x+self.mlp.down_proj(F.silu(gate)*up),state


@dataclass
class HybridCache:
    position:int
    states:tuple


class HybridOutput(NamedTuple):
    logits:torch.Tensor
    past_key_values:HybridCache|None


class DeltaSpectralLM(nn.Module):
    def __init__(self,c):
        super().__init__();self.config=c
        self.embed=nn.Embedding(c.vocab_size,c.dim);nn.init.normal_(self.embed.weight,std=.02)
        self.blocks=nn.ModuleList([Block(c,(i+1)%c.attention_every==0 or i==c.layers-1) for i in range(c.layers)])
        self.norm=Norm(c.dim)
        self.activation_checkpointing=False

    def get_input_embeddings(self):return self.embed

    def forward(self,input_ids,use_cache=False,past_key_values=None,logits_to_keep=0,**kw):
        if input_ids.ndim!=2 or input_ids.shape[1]==0:raise ValueError("nonempty [batch,time] IDs required")
        if past_key_values is not None and not use_cache:raise ValueError("past requires use_cache")
        position=0 if past_key_values is None else past_key_values.position
        old=(None,)*len(self.blocks) if past_key_values is None else past_key_values.states
        if len(old)!=len(self.blocks):raise ValueError("invalid cache layer count")
        x=self.embed(input_ids);states=[]
        for block,cache in zip(self.blocks,old):
            if self.training and self.activation_checkpointing and not use_cache:
                from torch.utils.checkpoint import checkpoint
                x=checkpoint(lambda z,layer=block:layer(z,None,position)[0],x,use_reentrant=False)
            else:
                x,new=block(x,cache,position)
                if use_cache:states.append(new)
        if logits_to_keep:x=x[:,-logits_to_keep:]
        return HybridOutput(logits=F.linear(self.norm(x),self.embed.weight),
            past_key_values=HybridCache(position+input_ids.shape[1],tuple(states)) if use_cache else None)

    @torch.inference_mode()
    def generate(self,input_ids,max_new_tokens=32,min_new_tokens=None,do_sample=False,use_cache=True,
                 attention_mask=None,**kw):
        if do_sample or not use_cache or min_new_tokens not in (None,max_new_tokens) or max_new_tokens<1:
            raise ValueError("V0.11 benchmark generation is cached fixed-length greedy")
        if attention_mask is not None and not bool(attention_mask.all()):
            raise ValueError("padding masks not supported by this native prototype")
        out=self(input_ids=input_ids,use_cache=True,logits_to_keep=1);tokens=[]
        for i in range(max_new_tokens):
            token=out.logits[:,-1].argmax(-1,keepdim=True);tokens.append(token)
            if i+1<max_new_tokens:
                out=self(token,use_cache=True,past_key_values=out.past_key_values,logits_to_keep=1)
        return torch.cat([input_ids]+tokens,dim=1)

    def delta_backend(self,backend):
        if backend not in ("torch","triton"):raise ValueError("invalid delta backend")
        if backend=="triton":gpu11.require()
        for m in self.modules():
            if isinstance(m,DeltaMixer):m.backend=backend
        return self

    def cache_bytes(self,cache):
        def size(x):
            if isinstance(x,tuple):return sum(size(t) for t in x)
            return x.numel()*x.element_size()
        return sum(size(x) for x in cache.states)


def family_config(family,k,rank,every,chunk,tiny=False):
    base=source_config(family,tiny=False)
    if tiny:
        return DeltaConfig(base.vocab_size,64,2,4,2,16,128,min(rank,16),min(every,2),chunk,k)
    return DeltaConfig(base.vocab_size,base.hidden_size,base.num_hidden_layers,base.num_attention_heads,
        base.num_key_value_heads,(getattr(base,"head_dim",None) or base.hidden_size//base.num_attention_heads),
        base.intermediate_size,rank,every,chunk,k)


def build_delta(c,variant,seed):
    """Parameter matched dense delta control; attention and recurrence unchanged."""
    torch.manual_seed(seed)
    native=DeltaSpectralLM(replace(c,spectral=True));target=count(native)
    if variant=="delta-spectral":return native,{"trainable_parameters":target,"target_native_parameters":target}
    del native
    torch.manual_seed(seed)
    full=DeltaSpectralLM(replace(c,spectral=False));original=count(full)
    if variant=="delta-dense-full":
        return full,{"trainable_parameters":original,"target_native_parameters":target}
    if variant!="delta-dense-matched":raise ValueError("unknown delta variant")
    del full
    slope=3*c.dim*c.layers
    width=max(8,round((c.ff-(original-target)/slope)/8)*8)
    torch.manual_seed(seed)
    m=DeltaSpectralLM(replace(c,spectral=False,ff=width))
    if abs(count(m)-target)/target>.01:raise ValueError("dense matching cannot preserve geometry at this budget")
    return m,{"trainable_parameters":count(m),"target_native_parameters":target,"original_dense_parameters":original}
