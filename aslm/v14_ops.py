"""Qwen-compatible progressive spectral operators; native ASLM stays unchanged."""
import math
from collections.abc import Mapping
import torch
from torch import nn
from torch.nn import functional as F
from .v11_delta import delta_scan


class SpectralLinear(nn.Module):
    """Individual input-block DCT top-K, shared by output rows; compact GEMM.

    W @ x = (W B.T) @ (B x) at full rank. Reduced support is lossy.
    The residual stream remains spatial; no dense weight reconstruction.
    """
    def __init__(self, weight, bias=None, k=6, tile=8):
        super().__init__()
        m,n=weight.shape
        if n%tile or not 1<=k<=tile:
            raise ValueError("input dimension must align with tile, 1 <= k <= tile")
        self.in_features,self.out_features,self.k,self.tile=n,m,k,tile
        self.blocks=n//tile
        j=torch.arange(tile,device=weight.device,dtype=torch.float32)
        basis=torch.cos(math.pi/tile*j[:,None]*(j[None,:]+.5))*math.sqrt(2/tile)
        basis[0]*=math.sqrt(.5)
        with torch.no_grad(),torch.autocast(device_type=weight.device.type,enabled=False):
            coeff=weight.float().reshape(m,self.blocks,tile)@basis.T
            support=coeff.square().sum(0).topk(k,dim=-1).indices.sort(-1).values
            compact=coeff.gather(-1,support[None].expand(m,-1,-1)).reshape(m,-1)
            energy=coeff.square().sum().clamp_min(1e-20)
            self.retained_energy=float(compact.square().sum()/energy)
        self.register_buffer("support",support)
        self.register_buffer("basis",basis[support].transpose(1,2).contiguous().to(weight.dtype))
        self.weight=nn.Parameter(compact.to(weight.dtype))
        self.bias=nn.Parameter(bias.detach().clone()) if bias is not None else None

    @classmethod
    def from_linear(cls,linear,k=6):
        return cls(linear.weight,linear.bias,k)

    def forward(self,x):
        flat=x.reshape(-1,self.blocks,self.tile).transpose(0,1)
        z=torch.bmm(flat,self.basis.to(x.dtype)).transpose(0,1).reshape(*x.shape[:-1],-1)
        return F.linear(z,self.weight.to(z.dtype),None if self.bias is None else self.bias.to(z.dtype))


class SpectralMLP(nn.Module):
    def __init__(self,old,k,precision="native"):
        super().__init__()
        self.precision=precision
        self.gate_proj=SpectralLinear.from_linear(old.gate_proj,k)
        self.up_proj=SpectralLinear.from_linear(old.up_proj,k)
        self.down_proj=SpectralLinear.from_linear(old.down_proj,k)
        self.act_fn=old.act_fn

    def forward(self,x):
        if self.precision=="fp32":
            # Keep compact weights in model dtype; compute the entire replacement
            # in FP32, with only one cast at the residual-stream boundary.
            with torch.autocast(device_type=x.device.type,enabled=False):
                z=x.float()
                return self.down_proj(self.act_fn(self.gate_proj(z))*self.up_proj(z)).to(x.dtype)
        return self.down_proj(self.act_fn(self.gate_proj(x))*self.up_proj(x))


class IdentityRotary(nn.Module):
    """Remove explicit RoPE rotations only, not causality or recurrent ordering."""
    def __init__(self,old):
        super().__init__()
        self.old=old

    def forward(self,*args,**kwargs):
        cos,sin=self.old(*args,**kwargs)
        return torch.ones_like(cos),torch.zeros_like(sin)


def _read_delta_cache(cache,idx):
    """Return (recurrent tensor, convolution tensor, API layout).

    Transformers 5.2 stores one pair per layer on the cache; intermediate
    DynamicCache releases store tensors on each layer; newer releases store
    dictionaries indexed by state number (Qwen's state index is zero).
    The state-number and layer-number axes are different.
    """
    if cache is None:return None,None,"none"
    if hasattr(cache,"get_recurrent_state") and hasattr(cache,"get_conv_state"):
        layer=cache.layers[idx] if hasattr(cache,"layers") else None
        if layer is not None and getattr(layer,"record_past",False):
            raise RuntimeError("V14 supports ordinary greedy cache, not rollback recording")
        return cache.get_recurrent_state(idx),cache.get_conv_state(idx),"multi"
    if hasattr(cache,"recurrent_states") and hasattr(cache,"conv_states"):
        return cache.recurrent_states[idx],cache.conv_states[idx],"legacy"
    if not hasattr(cache,"layers"):
        raise RuntimeError("Unsupported Qwen linear cache API")
    layer=cache.layers[idx]
    if getattr(layer,"record_past",False):
        raise RuntimeError("V14 supports ordinary greedy cache, not rollback recording")
    recurrent=getattr(layer,"recurrent_states",None)
    conv=getattr(layer,"conv_states",None)
    previous=getattr(layer,"has_previous_state",None)
    if isinstance(recurrent,Mapping) and isinstance(conv,Mapping):
        if not isinstance(previous,Mapping):
            raise RuntimeError("unsupported multi-state cache initialization metadata")
        if not previous.get(0,False):return None,None,"multi"
        return recurrent.get(0),conv.get(0),"multi"
    if isinstance(recurrent,Mapping) or isinstance(conv,Mapping):
        raise RuntimeError("inconsistent recurrent cache state layout")
    if hasattr(layer,"recurrent_states") and hasattr(layer,"conv_states"):
        if previous is False:return None,None,"scalar"
        return recurrent,conv,"scalar"
    raise RuntimeError("Unsupported Qwen linear cache API")


def _write_delta_cache(cache,idx,layout,mixed,tail,state,kernel,had_history):
    if layout=="none":return
    if layout=="legacy":
        cache.conv_states[idx]=tail
        cache.recurrent_states[idx]=state
    elif layout=="multi":
        # Multi-state DynamicCache expects NEW tokens, and infers no kernel
        # length from the prompt. Explicit kernel length also handles t < k.
        cache.update_conv_state(mixed,idx,state_idx=0,conv_kernel_size=kernel)
        cache.update_recurrent_state(state,idx,state_idx=0)
    elif layout=="scalar":
        # Earlier DynamicCache requires the padded/truncated tail on prefill;
        # subsequent updates consume only the new tokens.
        cache.update_conv_state(mixed if had_history else tail,idx)
        cache.update_recurrent_state(state,idx)
    else:
        raise RuntimeError(f"Unknown V14 recurrent cache layout {layout}")


class NativeDeltaSpectral(nn.Module):
    """Rank-reduced spectral projection + native ASLM delta_scan.

    Initialize from a head-wise slice of Qwen projections, causal convolution
    and output gate. Train the replacement, not the original recurrent rule.
    Legacy, scalar and dictionary-based DynamicCache linear layer APIs are supported.
    Greedy decoding only; cache rollback/speculative and beam paths not certified.
    """
    def __init__(self,old,k=6,rank=64,precision="native"):
        super().__init__()
        self.precision=precision
        self.layer_idx=old.layer_idx
        self.h=old.num_v_heads
        hk=old.num_k_heads
        if self.h%hk or rank%8 or rank>min(old.head_k_dim,old.head_v_dim):
            raise ValueError("V14 requires compatible grouped query/value heads and an aligned native rank")
        self.hk=hk
        self.dk=hk*rank
        self.conv_dim=2*self.dk+self.h*rank
        self.rank=rank
        self.d=self.h*rank
        self.chunk=16
        self.kernel=old.conv_kernel_size
        w=old.in_proj_qkv.weight
        device=w.device
        with torch.no_grad():
            qi=(torch.arange(hk,device=device)[:,None]*old.head_k_dim+torch.arange(rank,device=device)).flatten()
            vi=(torch.arange(self.h,device=device)[:,None]*old.head_v_dim+torch.arange(rank,device=device)).flatten()
            ix=torch.cat((qi,qi+old.key_dim,vi+2*old.key_dim))
            self.qkv=SpectralLinear(w[ix],k=k)
            self.z=SpectralLinear(old.in_proj_z.weight[vi],k=k)
            self.out=SpectralLinear(old.out_proj.weight[:,vi],k=k)
            self.conv=nn.Parameter(old.conv1d.weight[ix].detach().clone())
            self.beta=nn.Linear(old.hidden_size,self.h,bias=False,device=device,dtype=w.dtype)
            self.decay=nn.Linear(old.hidden_size,self.h,bias=False,device=device,dtype=w.dtype)
            self.beta.weight.copy_(old.in_proj_b.weight)
            self.decay.weight.copy_(old.in_proj_a.weight)
            self.dt_bias=nn.Parameter(old.dt_bias.detach().clone())
            self.A_log=nn.Parameter(old.A_log.detach().clone())
            self.norm_weight=nn.Parameter(old.norm.weight[:rank].detach().clone())
        self.eps=float(old.layer_norm_epsilon)

    def forward(self,hidden_states,cache_params=None,cache_position=None,attention_mask=None,cache=None,**kwargs):
        if self.precision=="fp32":
            with torch.autocast(device_type=hidden_states.device.type,enabled=False):
                return self._forward(hidden_states.float(),cache_params,cache_position,attention_mask,cache).to(hidden_states.dtype)
        return self._forward(hidden_states,cache_params,cache_position,attention_mask,cache)

    def _forward(self,hidden_states,cache_params=None,cache_position=None,attention_mask=None,cache=None):
        if cache is not None and cache_params is not None:
            raise ValueError("ambiguous recurrent cache")
        cache=cache if cache is not None else cache_params
        x=hidden_states
        b,t,_=x.shape
        if attention_mask is not None:
            if attention_mask.ndim!=2 or attention_mask.shape!=(b,t):
                raise ValueError("unsupported linear padding mask")
            x=x*attention_mask[...,None].to(x.dtype)
        mixed=self.qkv(x).transpose(1,2)
        state,history,layout=_read_delta_cache(cache,self.layer_idx)
        if (state is None)!=(history is None):
            raise RuntimeError("incomplete Qwen convolution/recurrent cache pair")
        if history is not None:
            if not torch.is_tensor(history) or not torch.is_tensor(state):
                raise RuntimeError("Qwen cache adapter expected tensors after unwrapping state index zero")
            if history.shape[:2]!=(b,self.conv_dim) or history.ndim!=3 or history.shape[-1]<self.kernel-1:
                raise RuntimeError(f"incompatible V14 convolution cache shape: {tuple(history.shape)}")
            if state.shape!=(b,self.h,self.rank,self.rank):
                raise RuntimeError(f"incompatible V14 recurrent cache shape: {tuple(state.shape)}")
        if history is None:
            context=F.pad(mixed,(self.kernel-1,0))
        else:
            context=torch.cat((history[...,-(self.kernel-1):],mixed),dim=-1) if self.kernel>1 else mixed
        f=F.silu(F.conv1d(context,self.conv.to(x.dtype),groups=self.conv_dim)).transpose(1,2)
        def heads(y,h):
            return y.reshape(b,t,h,self.rank).transpose(1,2)
        q,key,v=f.split((self.dk,self.dk,self.d),dim=-1)
        q,key=heads(q,self.hk),heads(key,self.hk)
        v=heads(v,self.h)
        if self.hk!=self.h:
            q=q.repeat_interleave(self.h//self.hk,dim=1)
            key=key.repeat_interleave(self.h//self.hk,dim=1)
        q=F.normalize(q.float(),dim=-1,eps=1e-6)/math.sqrt(self.rank)
        key=F.normalize(key.float(),dim=-1,eps=1e-6)
        beta=F.linear(x,self.beta.weight.to(x.dtype)).float().sigmoid().transpose(1,2)
        # Native ASLM delta rule, stable positive decay initialized from Qwen gates.
        decay=(-self.A_log.float().exp()*F.softplus(F.linear(x,self.decay.weight.to(x.dtype)).float()+self.dt_bias.float())).exp().clamp(1e-4,1.).transpose(1,2)
        if attention_mask is not None:
            mask=attention_mask[:,None,:].bool()
            beta=beta.masked_fill(~mask,0)
            decay=decay.masked_fill(~mask,1)
        y,new_state=delta_scan(q,key,v,beta,decay,state,self.chunk)
        if cache is not None:
            tail=F.pad(context,(max(0,self.kernel-context.shape[-1]),0))[...,-self.kernel:].contiguous()
            _write_delta_cache(cache,self.layer_idx,layout,mixed,tail,new_state,self.kernel,history is not None)
        y=y*torch.rsqrt(y.square().mean(-1,keepdim=True)+self.eps)*self.norm_weight.float()
        y=y.transpose(1,2).reshape(b,t,self.d)*F.silu(self.z(x).float())
        return self.out(y.to(x.dtype))


def backbone(model):
    base=model.model
    if not hasattr(base,"layers") or not hasattr(base,"rotary_emb"):
        raise ValueError("V14 requires a text-only Qwen3.5 CausalLM backbone")
    return base


def replaced(model):
    return [(i,name,getattr(layer,name)) for i,layer in enumerate(backbone(model).layers)
            for name in ("mlp","linear_attn")
            if isinstance(getattr(layer,name,None),(SpectralMLP,NativeDeltaSpectral))]
