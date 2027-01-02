"""V0.19.1: all 32 blocks use native spectral operators.

Keep FP32 residuals and recurrent state; BF16 large matrix products remain
available under autocast. The actual BF16/FP32 deployment paths are audited.
"""
from dataclasses import replace
import math
import torch
from torch import nn
from torch.nn import functional as F
from .v11_delta import FixedDeltaProjection, DeltaMixer, delta_scan, Norm, linear
from .v18_model import SpectralBlock, GlobalSpectralMixer, GlobalSpectralLM
from .v18_config import spectral_counts
from .v19_config import make_spec as old_spec, BUDGET


def counts(c):
    n = spectral_counts(c)
    # Replace the dense beta/decay projection in each delta block. Bias stays.
    saved = n["delta_layers"] * c.dim * (2*c.heads) * (64-c.k)//64
    n["trainable_parameters"] -= saved
    n["delta"] -= saved
    n["spectral_gate_parameters_saved"] = saved
    n["spectral_decoder_layers"] = c.layers
    return n


def make_spec(vocab_size=248320, **kw):
    c = old_spec(vocab_size, **kw)
    if kw.get("tiny"):
        return c
    # Keep the actual V19 width; use saved gate parameters as additional margin.
    if counts(c)["trainable_parameters"] > BUDGET:
        raise ValueError("V191 parameter budget exceeded")
    return c


def project(p, x, fp32=False):
    """Native gathered input; no dense spatial weight reconstruction."""
    z = x.index_select(-1, p.fixed_flat)
    if fp32:
        with torch.autocast(device_type=x.device.type, enabled=False):
            return F.linear(z.float(), p.weight.float(),
                            None if p.bias is None else p.bias.float())
    return F.linear(z.to(p.weight.dtype), p.weight, p.bias).float()


class StableDelta(DeltaMixer):
    def __init__(self, c):
        super().__init__(c)
        self.gates = linear(c, c.dim, 2*c.heads, True, True)
        self.gates.bias = nn.Parameter(torch.zeros(2*c.heads))

    def forward(self, x, cache=None):
        b,t,_ = x.shape
        def heads(z):
            return z.reshape(b,t,self.h,self.r).transpose(1,2)
        q,k,v = [heads(project(p,x)) for p in (self.q_proj,self.k_proj,self.v_proj)]
        with torch.autocast(device_type=x.device.type, enabled=False):
            q = F.normalize(q.float(),dim=-1,eps=1e-6)
            k = F.normalize(k.float(),dim=-1,eps=1e-6)
            beta, decay = project(self.gates,x,fp32=True).reshape(b,t,2,self.h).unbind(2)
            beta = beta.transpose(1,2).sigmoid()
            decay = .90+.099*decay.transpose(1,2).sigmoid()
            if cache is not None and (cache.shape != (b,self.h,self.r,self.r) or cache.dtype != torch.float32):
                raise ValueError("expected FP32 delta state")
            y,state = delta_scan(q,k,v.float(),beta,decay,cache,self.chunk)
            y = self.norm(y.float()).transpose(1,2).reshape(b,t,-1)
        return project(self.o_proj,y), state


class StableGlobal(GlobalSpectralMixer):
    def __init__(self,c):
        super().__init__(c)
        self.training_rank = self.r
        self.soft_fraction = 1.

    def pairs(self,full=False):
        if self.training:
            width = self.training_rank
            if width == self.r:
                return super().pairs(full=True)
            return self.frequency_scores.float().topk(width//2,dim=-1).indices.sort(-1).values
        return super().pairs(full=False)

    def forward(self,x,cache=None,position=0):
        b,t,_ = x.shape
        if self.training and cache is not None:
            raise ValueError("do not reuse caches during routing training")
        if not self.training and not torch.is_grad_enabled():
            pairs, weights = self.packed()
        else:
            pairs = self.pairs()
            weights = self._weights(pairs)
        width = pairs.shape[-1]*2
        qpair = pairs.repeat_interleave(self.h//self.kvh,dim=0)
        def proj(p,w,h):
            z = x.index_select(-1,p.fixed_flat)
            return F.linear(z.to(w.dtype),w).reshape(b,t,h,width).transpose(1,2)
        q,k,v = [proj(p,w,h) for p,w,h in zip((self.q_proj,self.k_proj,self.v_proj),
                    weights[:3],(self.h,self.kvh,self.kvh))]
        # Keep RoPE angles, rotations, attention scores and normalization FP32.
        # Compact K/V store the projection dtype after the FP32 rotation.
        cache_dtype = k.dtype
        with torch.autocast(device_type=x.device.type,enabled=False):
            q,k = q.float(),k.float()
            if self.training and self.learned_support:
                soft = self.frequency_scores.float().div(self.temperature).softmax(-1)*(self.r//2)
                chosen = soft.gather(-1,pairs)
                gate = (1+self.soft_fraction*(chosen.detach()-1)+(chosen-chosen.detach()))
                gate = gate.clamp_min(1e-8).sqrt().repeat_interleave(2,dim=-1)
                q = q*gate.repeat_interleave(self.h//self.kvh,dim=0)[None,:,None,:]
                k = k*gate[None,:,None,:]
            q = self._rope(q,qpair,position)
            k = self._rope(k,pairs,position).to(cache_dtype)
            if cache is not None:
                if len(cache)!=2 or cache[0].shape!=cache[1].shape or cache[0].shape!=(b,self.kvh,position,width):
                    raise ValueError("incompatible global spectral cache")
                k,v = torch.cat((cache[0],k),-2),torch.cat((cache[1],v),-2)
            elif position:
                raise ValueError("global spectral cache required")
            # Full prefill and continuation use the same FP32 SDPA equation,
            # with the original causal positions; compact KV is not expanded in storage.
            y = self._attention(q.contiguous(),k.float().contiguous(),v.float().contiguous(),position)
        y = y.transpose(1,2).reshape(b,t,-1)
        return F.linear(y.to(weights[3].dtype),weights[3]).float(),(k,v)


class AllSpectralBlock(SpectralBlock):
    def __init__(self,c,global_attention):
        nn.Module.__init__(self)
        self.global_attention=global_attention
        self.norm1,self.norm2=Norm(c.dim),Norm(c.dim)
        self.mixer = StableGlobal(c) if global_attention else StableDelta(c)
        self.mlp=nn.Module()
        self.mlp.gate_proj=linear(c,c.dim,c.ff,True,True)
        self.mlp.up_proj=linear(c,c.dim,c.ff,True,True)
        self.mlp.down_proj=linear(c,c.ff,c.dim,True,True)

    def forward(self,x,cache,position):
        x=x.float()
        norm=self.norm1(x)
        v,state=self.mixer(norm,cache,position) if self.global_attention else self.mixer(norm,cache)
        x=x+v.float()
        z=self.norm2(x)
        gate,up=project(self.mlp.gate_proj,z),project(self.mlp.up_proj,z)
        return x+project(self.mlp.down_proj,F.silu(gate)*up),state


class AllSpectralLM(GlobalSpectralLM):
    def __init__(self,c):
        # StudentLM supports a block factory; no dense teacher block is retained.
        from .v17_model import StudentLM
        StudentLM.__init__(self,c,block_factory=AllSpectralBlock)

    def forward(self,*args,**kwargs):
        # BF16 stored weights + FP32 residuals require autocast at the vocabulary head.
        # FP32 master training inherits the caller's autocast context.
        if self.lift.weight.dtype in (torch.bfloat16,torch.float16):
            with torch.autocast(device_type=self.lift.weight.device.type,dtype=self.lift.weight.dtype):
                return super().forward(*args,**kwargs)
        return super().forward(*args,**kwargs)

    def set_training_stage(self,stage_index):
        self.set_training_progress(stage_index,0.)

    def set_training_progress(self,stage_index,fraction):
        for block in self.blocks:
            if block.global_attention:
                m=block.mixer
                if stage_index==0:
                    # Anneal whole rotary pairs in hardware-aligned groups.
                    width=max(m.rank,8*math.ceil((m.r-(m.r-m.rank)*fraction)/8))
                    m.training_rank=width
                    m.soft_fraction=max(0.,1.-fraction)
                else:
                    m.training_rank=m.rank
                    m.soft_fraction=0.

    def architecture_report(self):
        rows=[]
        for i,b in enumerate(self.blocks):
            dense=[name for name,m in b.named_modules() if isinstance(m,nn.Linear)]
            if dense:
                raise AssertionError(f"non-spectral decoder projections: {i}: {dense}")
            rows.append({"layer":i+1,"kind":"global-spectral" if b.global_attention else "delta-spectral",
                         "dense_linear_projections":dense})
        return {"decoder_layers":len(rows),"all_decoder_blocks_spectral":True,"layers":rows,
                "embedding":"factorized tied vocabulary (not an ordinary full-size dense decoder projection)"}
