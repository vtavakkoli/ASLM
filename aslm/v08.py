"""Activation-aware, distilled spectral projections with direct tile execution."""
from dataclasses import dataclass, asdict
from pathlib import Path
import heapq
import math
import torch
from torch import nn
from torch.nn import functional as F
from .math import dct_rows
from .spectral import transform
from .smol import eligible, model_tensor_bytes
from . import gpu


@dataclass(frozen=True)
class Recipe08:
    tile: int = 8
    k: int = 56
    scope: str = "mlp"
    selection: str = "activation"
    adaptive: bool = False
    min_k: int = 16
    quantize: bool = True
    backend: str = "auto"
    persistent: bool = False
    qat: bool = True

    def __post_init__(self):
        if self.tile != 8 or not 1<=self.min_k<=self.k<=self.tile**2:
            raise ValueError("V0.8 requires 8x8 tiles and 1 <= min_k <= k <= 64")
        if self.scope not in ("mlp","attention","all") or self.selection not in ("magnitude","activation"):
            raise ValueError("invalid scope or selection")
        if self.backend not in ("auto","tile","gemm"):
            raise ValueError("invalid backend")
        if self.persistent and self.scope!="all":
            raise ValueError("persistent residual mode requires all projections")


def basis_for(tile, device):
    return torch.tensor(dct_rows(tile),dtype=torch.float32,device=device)


def matrix_to_tiles(w,basis):
    b=basis.shape[0]; m,n=w.shape
    return (basis @ w.float().reshape(m//b,b,n//b,b).permute(0,2,1,3) @ basis.T).flatten(-2)


def tiles_to_matrix(s,b):
    no,ni,_=s.shape
    return s.reshape(no,ni,b,b).permute(0,2,1,3).reshape(no*b,ni*b)


def names_for(model,recipe):
    names=[n for n,m in model.named_modules() if isinstance(m,nn.Linear) and eligible(n,recipe.scope)]
    if not names:
        raise ValueError("no compatible Llama projections")
    for n in names:
        m=model.get_submodule(n)
        if m.in_features%recipe.tile or m.out_features%recipe.tile:
            raise ValueError(f"{n}: shape not divisible by tile")
    return names


@torch.no_grad()
def calibrate(model, recipe, batches):
    """Diagonal second moments E[(DCT(x))^2] from calibration inputs only."""
    names=names_for(model,recipe)
    moments={}; counts={}; handles=[]
    for name in names:
        layer=model.get_submodule(name)
        moments[name]=torch.zeros(layer.in_features//recipe.tile,recipe.tile,device=layer.weight.device)
        counts[name]=0
        def hook(module,args,n=name):
            x=args[0].detach().reshape(-1,module.in_features)
            z=transform(x,basis_for(recipe.tile,x.device)).reshape(-1,module.in_features//recipe.tile,recipe.tile)
            moments[n].add_(z.square().sum(0))
            counts[n]+=z.shape[0]
        handles.append(layer.register_forward_pre_hook(hook))
    try:
        for i,ids in enumerate(batches,1):
            model(input_ids=ids,use_cache=False)
            print(f"Calibration {i}/{len(batches)}",flush=True)
    finally:
        for h in handles:
            h.remove()
    if any(c==0 for c in counts.values()):
        raise RuntimeError("calibration missed a projection")
    return {n:m/counts[n] for n,m in moments.items()}


def score_tiles(s,moment,b):
    if moment is None:
        return s.square()
    # Each input frequency is associated with its measured second moment.
    weights=moment[None,:,None,:].expand(s.shape[0],-1,b,-1).reshape_as(s)
    return s.square()*weights


def allocate_budgets(curves, tile_counts, target, min_k):
    """Greedy discrete marginal proxy improvement per coefficient, under global budget."""
    if not curves:
        raise ValueError("empty layer budget problem")
    ks=sorted({min_k,target,64}|{k for k in (16,24,32,40,48,56,60) if min_k<k<64})
    ks=[k for k in ks if min_k<=k<=64]
    plan={n:min_k for n in curves}; heap=[]
    remaining=(target-min_k)*sum(tile_counts.values())
    def enqueue(n,j):
        if j+1<len(ks):
            a,b=ks[j:j+2]
            cost=(b-a)*tile_counts[n]
            gain=curves[n][b-1]-curves[n][a-1]
            heapq.heappush(heap,(-gain/max(cost,1),n,j,cost))
    for n in curves:
        enqueue(n,0)
    while heap and remaining>0:
        _,n,j,cost=heapq.heappop(heap)
        if cost>remaining:
            continue
        plan[n]=ks[j+1]
        remaining-=cost
        enqueue(n,j+1)
    return plan


@torch.no_grad()
def make_plan(model,recipe,moments):
    names=names_for(model,recipe)
    if not recipe.adaptive:
        return {n:recipe.k for n in names}
    curves={}; tiles={}
    for n in names:
        layer=model.get_submodule(n); basis=basis_for(recipe.tile,layer.weight.device)
        s=matrix_to_tiles(layer.weight.detach(),basis)
        q=score_tiles(s,moments.get(n) if recipe.selection=="activation" else None,recipe.tile)
        v=q.sort(dim=-1,descending=True).values.sum((0,1))
        # Sum normalized local expected error proxies across layers, not a global loss bound.
        curves[n]=(v.cumsum(0)/v.sum().clamp_min(1e-30)*layer.out_features).cpu().tolist()
        tiles[n]=s.shape[0]*s.shape[1]
    return allocate_budgets(curves,tiles,recipe.k,recipe.min_k)


class TileLinear(nn.Module):
    """Train retained coefficients, then pack local indices once; no CSR expansion."""
    @torch.no_grad()
    def __init__(self,linear,k,recipe,moment=None,name=""):
        super().__init__()
        self.in_features=linear.in_features; self.out_features=linear.out_features
        self.tile=recipe.tile; self.k=k
        self.input_spectral=recipe.persistent and name.rsplit(".",1)[-1] in ("q_proj","k_proj","v_proj","gate_proj","up_proj")
        self.output_spectral=recipe.persistent and name.rsplit(".",1)[-1] in ("o_proj","down_proj")
        self.quantize=recipe.quantize; self.qat=recipe.qat
        self.backend=recipe.backend
        self.register_buffer("basis",basis_for(recipe.tile,linear.weight.device))
        s=matrix_to_tiles(linear.weight.detach(),self.basis)
        q=score_tiles(s,moment if recipe.selection=="activation" else None,self.tile)
        idx=q.topk(k,dim=-1).indices.sort(dim=-1).values
        selected=s.gather(-1,idx)
        self.register_buffer("indices",idx.to(torch.uint8))
        self.values=nn.Parameter(selected.contiguous())
        bias=None if linear.bias is None else linear.bias.detach().clone()
        if bias is not None and self.output_spectral:
            bias=transform(bias,self.basis).to(bias.dtype)
        self.register_buffer("bias",bias)
        self.original_energy=float(s.square().sum())
        self.retained_energy=float(selected.square().sum())
        self.proxy_energy=float(q.sum())
        self.proxy_retained=float(q.gather(-1,idx).sum())
        self.original_bytes=linear.weight.numel()*linear.weight.element_size()
        self.frozen=False; self._cache=None

    def _apply(self,fn,recurse=True):
        self._cache=None
        return super()._apply(fn,recurse)

    def effective_values(self):
        if self.frozen:
            return self.codes.float()*self.scales.unsqueeze(-1)
        if self.quantize and self.qat:
            scale=self.values.detach().abs().amax(-1,keepdim=True).clamp_min(1e-12)/127
            rounded=(self.values/scale).round().clamp(-127,127)*scale
            return self.values+(rounded-self.values).detach()
        return self.values

    def spectrum(self):
        v=self.effective_values()
        s=v.new_zeros((*v.shape[:-1],self.tile**2)).scatter(-1,self.indices.long(),v)
        return tiles_to_matrix(s,self.tile)

    @torch.no_grad()
    def pack(self):
        if self.frozen:
            return
        val=self.values.detach().float()
        scale=val.abs().amax(-1).clamp_min(1e-12)/127 if self.quantize else torch.ones_like(val[...,0])
        code=(val/scale.unsqueeze(-1)).round().clamp(-127,127).to(torch.int8) if self.quantize else val
        # The indices are sorted. Each tile has TILE+1 local row offsets.
        cut=torch.arange(self.tile+1,device=val.device,dtype=torch.int16)*self.tile
        offsets=(self.indices.to(torch.int16).unsqueeze(-1)<cut).sum(-2).to(torch.uint8)
        self.register_buffer("codes",code.contiguous())
        self.register_buffer("scales",scale.contiguous())
        self.register_buffer("offsets",offsets.contiguous())
        del self.values
        self.frozen=True
        if self.backend=="auto":
            self.backend="tile" if code.is_cuda and gpu.available() else "gemm"
        if self.backend=="tile" and (not code.is_cuda or not gpu.available()):
            raise RuntimeError("tile backend requires CUDA and Triton")

    def forward(self,x):
        original=x.shape
        z=x.reshape(-1,self.in_features).float()
        if not self.input_spectral:
            z=transform(z,self.basis)
        if self.frozen and self.backend=="tile":
            y=gpu.tile_mm(z,self.indices,self.codes,self.offsets,self.scales,self.tile,self.out_features)
        else:
            if self.frozen:
                if self._cache is None:
                    self._cache=self.spectrum().contiguous()
                s=self._cache
            else:
                s=self.spectrum()
            y=F.linear(z,s)
        if not self.output_spectral:
            y=transform(y,self.basis.T)
        y=y.reshape(*original[:-1],self.out_features).to(x.dtype)
        return y if self.bias is None else y+self.bias.to(y.dtype)


class SpectralEmbedding(nn.Module):
    """Retain tied embedding weights in spatial coordinates; transform its output once."""
    def __init__(self,embedding,tile):
        super().__init__()
        self.embedding=embedding
        self.register_buffer("basis",basis_for(tile,embedding.weight.device))
    @property
    def weight(self):
        return self.embedding.weight
    def forward(self,ids):
        x=self.embedding(ids)
        return transform(x,self.basis).to(x.dtype)


class SpectralNorm(nn.Module):
    """RMSNorm in orthonormal residual coordinates; D diag(weight) D^T per tile."""
    def __init__(self,norm,tile,spatial_output=False):
        super().__init__()
        self.eps=float(norm.variance_epsilon)
        self.spatial_output=spatial_output
        basis=basis_for(tile,norm.weight.device)
        weight=norm.weight.detach().float().reshape(-1,tile)
        self.register_buffer("basis",basis)
        self.register_buffer("matrix",(basis[None]*weight[:,None,:])@basis.T)
    def forward(self,x):
        z=x.float()
        z=z*torch.rsqrt(z.square().mean(-1,keepdim=True)+self.eps)
        y=torch.einsum("...bi,boi->...bo",z.reshape(*z.shape[:-1],-1,self.basis.shape[0]),self.matrix).flatten(-2)
        if self.spatial_output:
            y=transform(y,self.basis.T)
        return y.to(x.dtype)


@torch.no_grad()
def persistent_residual(model,recipe):
    if model.config.model_type!="llama":
        raise ValueError("persistent residual adapter is restricted to Llama models")
    core=model.model
    core.embed_tokens=SpectralEmbedding(core.embed_tokens,recipe.tile)
    for layer in core.layers:
        layer.input_layernorm=SpectralNorm(layer.input_layernorm,recipe.tile)
        layer.post_attention_layernorm=SpectralNorm(layer.post_attention_layernorm,recipe.tile)
    core.norm=SpectralNorm(core.norm,recipe.tile,spatial_output=True)


@torch.no_grad()
def convert(model,recipe,plan,moments=None):
    names=names_for(model,recipe)
    if set(names)!=set(plan):
        raise ValueError("plan must cover exactly the selected projections")
    for p in model.parameters():
        p.requires_grad_(False)
    for i,name in enumerate(names,1):
        parent,leaf=name.rsplit(".",1)
        layer=model.get_submodule(name)
        new=TileLinear(layer,plan[name],recipe,(moments or {}).get(name),name)
        setattr(model.get_submodule(parent),leaf,new)
        if i%30==0 or i==len(names):
            print(f"Spectral conversion {i}/{len(names)}",flush=True)
    if recipe.persistent:
        persistent_residual(model,recipe)
    return model.eval()


def layers08(model):
    return [m for m in model.modules() if isinstance(m,TileLinear)]


def pack_all(model):
    for m in layers08(model):
        m.pack()
    return model.eval()


def storage08(model):
    layers=layers08(model)
    tot=sum(m.original_bytes for m in layers)
    # Include basis, offsets, scale, code and local index bytes, not just values.
    stored=sum(sum(t.numel()*t.element_size() for t in m.buffers())+
               sum(t.numel()*t.element_size() for t in m.parameters()) for m in layers)
    cache=sum(m._cache.numel()*m._cache.element_size() for m in layers if m._cache is not None)
    energy=sum(m.original_energy for m in layers)
    pe=sum(m.proxy_energy for m in layers)
    tiles=sum(m.in_features*m.out_features//m.tile**2 for m in layers)
    tensor_bytes=model_tensor_bytes(model)
    return {"layers":len(layers),"backend":sorted(set(m.backend for m in layers)),
            "mean_k_weighted":sum(m.k*m.in_features*m.out_features//m.tile**2 for m in layers)/max(1,tiles),
            "k_min":min(m.k for m in layers),"k_max":max(m.k for m in layers),
            "retained_energy":sum(m.retained_energy for m in layers)/max(energy,1e-30),
            "selected_proxy_energy":sum(m.proxy_retained for m in layers)/max(pe,1e-30),
            "original_projection_bytes":tot,"packed_projection_bytes":stored,
            "projection_storage_ratio":tot/max(1,stored),"expanded_cache_bytes":cache,
            "model_tensor_bytes":tensor_bytes,"model_and_execution_cache_bytes":tensor_bytes+cache}


def save08(model,tokenizer,recipe,plan,folder):
    folder=Path(folder); folder.mkdir(parents=True,exist_ok=False)
    model.config.save_pretrained(folder)
    model.generation_config.save_pretrained(folder)
    tokenizer.save_pretrained(folder)
    torch.save({"recipe":asdict(recipe),"plan":plan,"state":model.state_dict(),
                "dtype":str(model.get_input_embeddings().weight.dtype).split(".")[-1],
                "layer_metadata":{n:[m.original_energy,m.retained_energy,m.proxy_energy,m.proxy_retained,m.original_bytes]
                              for n,m in model.named_modules() if isinstance(m,TileLinear)}},folder/"aslm-v08.pt")


def load08(folder,device="cpu",backend=None):
    from transformers import AutoConfig,AutoModelForCausalLM,AutoTokenizer,GenerationConfig
    folder=Path(folder)
    cp=torch.load(folder/"aslm-v08.pt",map_location="cpu",weights_only=True)
    opts=dict(cp["recipe"])
    if backend is not None:
        opts["backend"]=backend
    elif str(device).startswith("cpu"):
        opts["backend"]="gemm"
    r=Recipe08(**opts)
    cfg=AutoConfig.from_pretrained(folder,trust_remote_code=False)
    model=AutoModelForCausalLM.from_config(cfg).to(device=device,dtype=getattr(torch,cp["dtype"]))
    model.generation_config=GenerationConfig.from_pretrained(folder)
    convert(model,r,cp["plan"])
    pack_all(model)
    model.load_state_dict(cp["state"],strict=True)
    for n,v in cp["layer_metadata"].items():
        m=model.get_submodule(n)
        m.original_energy,m.retained_energy,m.proxy_energy,m.proxy_retained,m.original_bytes=v
    return model.eval(),AutoTokenizer.from_pretrained(folder,trust_remote_code=False)
