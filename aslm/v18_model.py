"""Frequency-pair routed global attention with physically compact Q/K/V and KV caches.

Routing is across native head coordinates paired by their original rotary
frequencies, not a Fourier transform over the time axis. Each KV group shares
the same support with its query heads. No future token participates in routing.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from .v11_delta import Block, Norm, DeltaMixer, linear
from .v17_model import StudentLM


class GlobalSpectralMixer(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.h,self.kvh,self.r=c.heads,c.kv_heads,c.head_dim
        self.rank=c.global_rank;self.use_rope=c.rope
        self.temperature=c.routing_temperature
        self.learned_support=c.learned_support
        self.rope_theta=c.rope_theta
        self.q_proj=linear(c,c.dim,self.h*self.r,True,True)
        self.k_proj=linear(c,c.dim,self.kvh*self.r,True,True)
        self.v_proj=linear(c,c.dim,self.kvh*self.r,True,True)
        # Native coefficient-space output bank. Active columns are gathered
        # directly; no full-head zero padding or spatial reconstruction.
        self.o_weight=nn.Parameter(torch.empty(c.dim,self.h*self.r))
        nn.init.normal_(self.o_weight,std=.02)
        base=-torch.linspace(0,.1,self.r//2).expand(self.kvh,-1).clone()
        if c.learned_support:self.frequency_scores=nn.Parameter(base)
        else:self.register_buffer("frequency_scores",base)
        self.warmup=False
        self._packed=None
        self._gqa_disabled=False

    def train(self,mode=True):
        if self.training!=mode:self._packed=None
        return super().train(mode)

    def _apply(self,fn,recurse=True):
        # Keep small routing scores FP32 so BF16 deployment cannot round
        # near-tied score order differently from trained FP32 master scores.
        scores=self.frequency_scores.detach().float().clone()
        self._packed=None;self._gqa_disabled=False
        result=super()._apply(fn,recurse=recurse)
        self.frequency_scores.data=scores.to(self.frequency_scores.device)
        return result

    def pairs(self,full=False):
        if full:
            return torch.arange(self.r//2,device=self.frequency_scores.device).expand(self.kvh,-1)
        return self.frequency_scores.float().topk(self.rank//2,dim=-1).indices.sort(-1).values

    def row_ids(self,pairs,query=False):
        if query:pairs=pairs.repeat_interleave(self.h//self.kvh,dim=0)
        h=pairs.shape[0]
        ids=(pairs[...,None]*2+torch.arange(2,device=pairs.device)).flatten(1)
        return (ids+torch.arange(h,device=pairs.device)[:,None]*self.r).flatten()

    def _weights(self,pairs):
        qids=self.row_ids(pairs,True);kids=self.row_ids(pairs)
        return (self.q_proj.weight.index_select(0,qids),
                self.k_proj.weight.index_select(0,kids),
                self.v_proj.weight.index_select(0,kids),
                self.o_weight.index_select(1,qids))

    def packed(self):
        params=(self.frequency_scores,self.q_proj.weight,self.k_proj.weight,self.v_proj.weight,self.o_weight)
        versions=tuple(p._version for p in params)
        if self._packed is None or self._packed[0]!=versions:
            pairs=self.pairs()
            self._packed=(versions,pairs,self._weights(pairs))
        return self._packed[1:]

    def _rope(self,x,pairs,position):
        if not self.use_rope:return x
        # Selected pairs retain their original frequencies; do not renumber.
        inv=torch.exp((-2*math.log(self.rope_theta)/self.r)*pairs.float())
        times=torch.arange(position,position+x.shape[-2],device=x.device,dtype=torch.float32)
        angle=inv[:,None,:]*times[None,:,None]
        co,si=angle.cos().to(x.dtype),angle.sin().to(x.dtype)
        a,b=x[...,::2],x[...,1::2]
        return torch.stack((a*co-b*si,a*si+b*co),dim=-1).flatten(-2)

    def _attention(self,q,k,v,position):
        t=q.shape[-2]
        mask=None
        if position and t>1:
            mask=torch.arange(k.shape[-2],device=q.device)[None,:]<=torch.arange(position,position+t,device=q.device)[:,None]
        kwargs={"is_causal":position==0,"attn_mask":mask}
        # Use native GQA when available; repeat only temporary operands on
        # fallback. Persistent cache always has kv_heads, not query heads.
        if (q.is_cuda and self.h!=self.kvh and not self._gqa_disabled
                and q.dtype in (torch.float16,torch.bfloat16)
                and torch.cuda.get_device_capability(q.device)[0]>=8):
            try:return F.scaled_dot_product_attention(q,k,v,enable_gqa=True,**kwargs)
            except (TypeError,NotImplementedError):self._gqa_disabled=True
            except RuntimeError as err:
                msg=str(err).lower()
                if not any(s in msg for s in ("not supported","no available kernel","no viable backend","not implemented")):raise
                self._gqa_disabled=True
        if self.h!=self.kvh:
            k=k.repeat_interleave(self.h//self.kvh,dim=1)
            v=v.repeat_interleave(self.h//self.kvh,dim=1)
        return F.scaled_dot_product_attention(q,k,v,**kwargs)

    def forward(self,x,cache=None,position=0):
        b,t,_=x.shape
        full=self.training and self.warmup
        if self.training and cache is not None:raise ValueError("do not reuse caches during routing training")
        if not self.training and not torch.is_grad_enabled():
            pairs,weights=self.packed()
        else:
            pairs=self.pairs(full)
            weights=self._weights(pairs)
        width=pairs.shape[1]*2
        qpair=pairs.repeat_interleave(self.h//self.kvh,dim=0)
        def project(p,w,h):
            z=x.index_select(-1,p.fixed_flat)
            return F.linear(z,w).reshape(b,t,h,width).transpose(1,2)
        q,k,v=(project(p,w,h) for p,w,h in zip((self.q_proj,self.k_proj,self.v_proj),weights[:3],
                                               (self.h,self.kvh,self.kvh)))
        if self.training and self.learned_support:
            soft=self.frequency_scores.float().div(self.temperature).softmax(-1)*(self.r//2)
            chosen=soft.gather(-1,pairs)
            # Full-bank soft warmup, then hard routing with straight-through
            # score gradients. All forward hard gates equal one numerically.
            gate=chosen if full else (1.+(chosen-chosen.detach()))
            gate=gate.clamp_min(1e-8).sqrt().repeat_interleave(2,dim=-1)
            q=q*gate.repeat_interleave(self.h//self.kvh,dim=0)[None,:,None,:].to(q.dtype)
            k=k*gate[None,:,None,:].to(k.dtype)
        q=self._rope(q,qpair,position);k=self._rope(k,pairs,position)
        if cache is not None:
            if len(cache)!=2 or cache[0].shape!=cache[1].shape or cache[0].shape!=(b,self.kvh,position,width):
                raise ValueError("incompatible global spectral cache")
            k=torch.cat((cache[0],k),dim=-2);v=torch.cat((cache[1],v),dim=-2)
        elif position:raise ValueError("global spectral cache required for nonzero position")
        y=self._attention(q.contiguous(),k.contiguous(),v.contiguous(),position)
        out=F.linear(y.transpose(1,2).reshape(b,t,-1),weights[3])
        return out,(k,v)

    def routing_report(self):
        pairs=self.pairs().detach().cpu().tolist()
        packed_bytes=0 if self._packed is None else sum(w.numel()*w.element_size() for w in self._packed[2])
        return {"pairs":pairs,"candidate_width":self.r,"active_width":self.rank,
                "rope":self.use_rope,"learned_support":self.learned_support,
                "packed_weight_bytes":packed_bytes,"gqa_fallback":self._gqa_disabled}


class SpectralBlock(Block):
    def __init__(self,c,global_attention):
        nn.Module.__init__(self)
        self.global_attention=global_attention
        self.norm1=Norm(c.dim);self.norm2=Norm(c.dim)
        self.mixer=GlobalSpectralMixer(c) if global_attention else DeltaMixer(c)
        self.mlp=nn.Module()
        self.mlp.gate_proj=linear(c,c.dim,c.ff,True,c.native_intermediates)
        self.mlp.up_proj=linear(c,c.dim,c.ff,True,c.native_intermediates)
        self.mlp.down_proj=linear(c,c.ff,c.dim,c.native_intermediates,True)


class GlobalSpectralLM(StudentLM):
    def __init__(self,c):
        super().__init__(c,block_factory=SpectralBlock)

    def set_training_stage(self,stage_index):
        for block in self.blocks:
            if block.global_attention:block.mixer.warmup=stage_index==0

    @torch.no_grad()
    def routing_report(self,cache=None):
        rows=[];global_bytes=0;delta_bytes=0
        for i,block in enumerate(self.blocks):
            if block.global_attention:
                row=block.mixer.routing_report();row["layer"]=i
                if cache is not None:
                    size=sum(t.numel()*t.element_size() for t in cache.states[i])
                    row["actual_kv_bytes"]=size;global_bytes+=size
                rows.append(row)
            elif cache is not None:
                t=cache.states[i];delta_bytes+=t.numel()*t.element_size()
        return {"global_layers":rows,"actual_global_kv_bytes":global_bytes,
                "actual_delta_state_bytes":delta_bytes,"total_cache_bytes":global_bytes+delta_bytes,
                "cache_tokens":cache.position if cache is not None else None,
                "additional_packed_weight_bytes":sum(row["packed_weight_bytes"] for row in rows)}
