"""Hardware-aware spectral codec, regular-column routing and native training."""
from dataclasses import dataclass, asdict
from pathlib import Path
import math
import torch
from torch import nn
from torch.nn import functional as F
from .v08 import (basis_for,matrix_to_tiles,tiles_to_matrix,names_for,TileLinear,
                 persistent_residual,storage08)
from .spectral import transform
from .smol import model_tensor_bytes
from . import gpu09
from .v09_profile import stage


@dataclass(frozen=True)
class Recipe09:
    k: int = 32
    scope: str = "mlp"
    layout: str = "columns"
    selection: str = "activation"
    codec: str = "int8"
    backend: str = "auto"
    activation_dtype: str = "bfloat16"
    persistent: bool = False
    progressive_tol: float | None = None
    native: bool = False
    tile: int = 8

    def __post_init__(self):
        if self.tile != 8 or not 1<=self.k<=64:
            raise ValueError("8x8 tiles require K in [1,64]")
        if self.layout not in ("topk","columns") or self.scope not in ("mlp","attention","all"):
            raise ValueError("invalid layout or scope")
        if self.selection not in ("activation","magnitude"):
            raise ValueError("invalid selection")
        if self.layout=="columns" and self.k%8:
            raise ValueError("column groups require K divisible by 8")
        if self.codec not in ("int8","bfloat16","float32") or self.activation_dtype not in ("bfloat16","float32"):
            raise ValueError("invalid codec or activation precision")
        if self.backend not in ("auto","cuda","reference"):
            raise ValueError("invalid backend")
        if self.layout=="topk" and (self.codec=="bfloat16" or self.progressive_tol is not None or self.native):
            raise ValueError("topk reference supports int8/float32 only, without progressive/native")
        if self.progressive_tol is not None and (not math.isfinite(self.progressive_tol) or self.progressive_tol<0):
            raise ValueError("progressive tolerance must be finite and nonnegative")
        if (self.persistent or self.native) and self.scope!="all":
            raise ValueError("persistent/native residuals require all projections")
        if self.native and self.persistent:
            raise ValueError("native residuals and pretrained coordinate adapter are distinct")


def column_support(s,moment,c):
    """Choose one ordered set of input frequencies shared by all 8 output rows."""
    q=s.square().sum(-2)
    if moment is not None:
        q=q*moment[None]
    return q.topk(c,dim=-1,sorted=True).indices


class ColumnLinear(nn.Module):
    """Regular input-column groups inside every spectral tile.

    Floating-point parameters are directly optimized in spectral coordinates;
    pack() discards training parameters and writes codec-native buffers.
    """
    @torch.no_grad()
    def __init__(self,linear,recipe,moment=None,name="",native_init=False):
        super().__init__()
        self.in_features=linear.in_features
        self.out_features=linear.out_features
        self.ni=self.in_features//8; self.no=self.out_features//8
        self.c=recipe.k//8; self.k=recipe.k
        self.codec=recipe.codec; self.backend=recipe.backend
        self.activation_dtype=recipe.activation_dtype
        self.progressive_tol=recipe.progressive_tol
        self.collect_budget=False; self.budget_counts=None
        self.train_cols=self.c
        self.frozen=False; self._cache={}
        persistent=recipe.persistent or recipe.native
        leaf=name.rsplit(".",1)[-1]
        self.input_spectral=persistent and leaf in ("q_proj","k_proj","v_proj","gate_proj","up_proj")
        self.output_spectral=persistent and leaf in ("o_proj","down_proj")
        self.register_buffer("basis",basis_for(8,linear.weight.device))
        shape=(self.no,self.ni,8,self.c)
        if native_init:
            # Direct spectral parameters: no spatial weight conversion/teacher.
            idx=torch.rand(self.no,self.ni,8,device=linear.weight.device).argsort(-1)[...,:self.c]
            val=torch.empty(shape,device=linear.weight.device,dtype=torch.float32)
            val.normal_(std=0.02*math.sqrt(8/self.c))
            self.original_energy=None;self.retained_energy=None
        else:
            s=matrix_to_tiles(linear.weight.detach(),self.basis).reshape(self.no,self.ni,8,8)
            idx=column_support(s,moment if recipe.selection=="activation" else None,self.c)
            val=s.gather(-1,idx.unsqueeze(-2).expand(shape))
            self.original_energy=float(s.square().sum())
            self.retained_energy=float(val.square().sum())
        self.register_buffer("indices",idx.to(torch.uint8).contiguous())
        self.values=nn.Parameter(val.contiguous())
        bias=None if linear.bias is None else linear.bias.detach().clone()
        if bias is not None and self.output_spectral and not native_init:
            bias=transform(bias,self.basis).to(bias.dtype)
        if native_init and bias is not None:
            self.bias=nn.Parameter(bias)
        else:
            self.register_buffer("bias",bias)
        self.original_bytes=linear.weight.numel()*linear.weight.element_size()

    def _apply(self,fn,recurse=True):
        self._cache.clear()
        self.budget_counts=None
        return super()._apply(fn,recurse)

    def effective(self):
        if self.frozen:
            return self.codes.float()*self.scales[...,None,None]
        v=self.values
        if self.codec=="int8":
            scale=v.detach().abs().amax((-2,-1),keepdim=True).clamp_min(1e-12)/127
            q=(v/scale).round().clamp(-127,127)*scale
            return v+(q-v).detach()
        if self.codec=="bfloat16":
            return v+(v.bfloat16().float()-v).detach()
        return v

    def spectrum(self,count=None):
        count=self.c if count is None else count
        v=self.effective()[...,:count]
        idx=self.indices[...,:count].long().unsqueeze(-2).expand_as(v)
        s=v.new_zeros(self.no,self.ni,8,8).scatter(-1,idx,v)
        return tiles_to_matrix(s.flatten(-2),8)

    @torch.no_grad()
    def pack(self):
        if self.frozen:
            return
        v=self.values.detach().float()
        scale=v.abs().amax((-2,-1)).clamp_min(1e-12)/127 if self.codec=="int8" else torch.ones_like(v[...,0,0])
        if self.codec=="int8":
            q=(v/scale[...,None,None]).round().clamp(-127,127).to(torch.int8)
        else:
            q=v.to(getattr(torch,self.codec))
        self.register_buffer("codes",q.contiguous())
        self.register_buffer("scales",scale.contiguous())
        del self.values
        self.frozen=True
        if self.backend=="auto":
            self.backend="cuda" if q.is_cuda and gpu09.available() else "reference"
        if self.backend=="cuda" and (not q.is_cuda or not gpu09.available()):
            raise RuntimeError("V0.9 CUDA backend requires Triton and CUDA")
        if self.progressive_tol is not None:
            # l2 norm of each omitted column of the packed full-cap operator.
            # ||E z||_2 <= sum_j ||E[:,j]||_2 |z_j| by triangle inequality.
            vals=self.effective()
            stages=list(range(min(2,self.c),self.c+1))
            norms=[]
            for n in stages:
                tail=vals[...,n:].square().sum(-2)
                per=tail.new_zeros(self.no,self.ni,8).scatter(-1,self.indices[...,n:].long(),tail)
                norms.append(per.sum(0).sqrt().flatten())
            self.register_buffer("tiers",torch.tensor(stages,device=v.device,dtype=torch.int32))
            self.register_buffer("tail_norms",torch.stack(norms))
            self.register_buffer("full_norm",vals.square().sum().sqrt())

    def route(self,z):
        with stage("progressive_bound",z.device):
            zf=z.float()
            bound=zf.abs()@self.tail_norms.T
            limit=self.progressive_tol*zf.norm(dim=-1,keepdim=True)*self.full_norm
            # Final tier has zero bound and always qualifies.
            choice=(bound<=limit).to(torch.int32).argmax(-1)
            budget=self.tiers[choice]
            if self.collect_budget:
                counts=(budget[:,None]==self.tiers[None]).sum(0)
                self.budget_counts=counts if self.budget_counts is None else self.budget_counts+counts
        return budget

    def reference_mm(self,z,budget):
        def weight(c):
            if not self.frozen:
                return self.spectrum(c)
            if c not in self._cache:
                self._cache[c]=self.spectrum(c).contiguous()
            return self._cache[c]
        if budget is None:
            return F.linear(z.float(),weight(self.c if self.frozen else self.train_cols))
        y=z.new_zeros((z.shape[0],self.out_features),dtype=torch.float32)
        for c in range(min(2,self.c),self.c+1):
            # Reference intentionally evaluates candidate tiers densely. Only the
            # CUDA backend skips loads and accumulation for omitted groups.
            y=y+F.linear(z.float(),weight(c))*(budget==c)[:,None]
        return y

    def forward(self,x):
        flat=x.reshape(-1,self.in_features)
        dtype=getattr(torch,self.activation_dtype)
        with stage("input_dct_cast",x.device):
            if self.input_spectral:
                z=flat.float().to(dtype)
            elif self.frozen and self.backend=="cuda":
                z=gpu09.dct8(flat,self.basis,dtype)
            else:
                z=transform(flat,self.basis).to(dtype)
        budget=self.route(z) if self.frozen and self.progressive_tol is not None else None
        if self.frozen and self.backend=="cuda":
            with stage("packed_dequant_mac_inverse_fused",x.device):
                y=gpu09.columns_mm(z,self.indices,self.codes,self.scales,self.basis,self.out_features,
                                    not self.output_spectral,budget)
        else:
            with stage("spectral_reference_gemm",x.device):
                y=self.reference_mm(z,budget)
            if not self.output_spectral:
                with stage("inverse_dct",x.device):
                    y=transform(y,self.basis.T)
        y=y.reshape(*x.shape[:-1],self.out_features).to(x.dtype)
        return y if self.bias is None else y+self.bias.to(y.dtype)


class ProfiledTopK(TileLinear):
    """V0.8 arbitrary top-K control, with phase attribution in V0.9."""
    def forward(self,x):
        from . import gpu
        with stage("topk_input_dct",x.device):
            z=x.reshape(-1,self.in_features).float()
            if not self.input_spectral:
                z=transform(z,self.basis)
        with stage("topk_packed_mac" if self.frozen and self.backend=="tile" else "topk_reference_gemm",x.device):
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
            with stage("topk_inverse_dct",x.device):
                y=transform(y,self.basis.T)
        y=y.reshape(*x.shape[:-1],self.out_features).to(x.dtype)
        return y if self.bias is None else y+self.bias.to(y.dtype)


@torch.no_grad()
def convert09(model,r,moments=None):
    from .v08 import Recipe08
    if (r.persistent or r.native) and model.config.model_type!="llama":
        raise ValueError("spectral residuals support Llama-style models only")
    for p in model.parameters():
        p.requires_grad_(r.native)
    names=names_for(model,r)
    for i,name in enumerate(names,1):
        parent,leaf=name.rsplit(".",1)
        old=model.get_submodule(name)
        moment=(moments or {}).get(name)
        if r.layout=="columns":
            new=ColumnLinear(old,r,moment,name,native_init=r.native)
        else:
            v8=Recipe08(k=r.k,min_k=1,scope=r.scope,selection=r.selection,
                          quantize=r.codec=="int8",persistent=r.persistent,
                          backend={"auto":"auto","cuda":"tile","reference":"gemm"}[r.backend])
            new=ProfiledTopK(old,r.k,v8,moment,name)
        setattr(model.get_submodule(parent),leaf,new)
        if i%30==0 or i==len(names):
            print(f"V0.9 conversion {i}/{len(names)}",flush=True)
    if r.persistent:
        persistent_residual(model,r)
    # Native embeddings, residuals, RMSNorm weights and tied output head are
    # learned directly in spectral coordinates. Q/K/V and MLP nonlinearities
    # use spatial intermediate coordinates; o/down return spectral residuals.
    return model.eval()


def layers09(model):
    return [m for m in model.modules() if isinstance(m,(ColumnLinear,ProfiledTopK))]


def pack09(model):
    for m in layers09(model):
        m.pack()
    return model.eval()


def budget_statistics(model):
    rows=[]
    for m in layers09(model):
        if isinstance(m,ColumnLinear) and m.budget_counts is not None:
            n=m.budget_counts.detach().cpu().tolist()
            tiers=m.tiers.cpu().tolist()
            tiles=m.no*m.ni
            rows.append((sum(c*t*8*tiles for c,t in zip(n,tiers)),sum(n)*tiles,sum(n)*tiles*m.k))
    if not rows:
        return None
    used,total,full=map(sum,zip(*rows))
    return {"layer_token_tile_count":total,"mean_effective_k":used/max(1,total),
            "fraction_of_full_packed_coefficients":used/max(1,full),
            "note":"instrumented requests; not measured FLOPs or end-to-end guarantee"}


def storage09(model):
    layers=layers09(model)
    if layers and isinstance(layers[0],ProfiledTopK):
        return storage08(model)
    if not layers:
        return {"layers":0,"model_tensor_bytes":model_tensor_bytes(model),"expanded_cache_bytes":0}
    total=sum(m.original_bytes for m in layers)
    # Parameters and buffers include routing vectors and packed values.
    stored=sum(sum(t.numel()*t.element_size() for t in m.buffers())+
               sum(t.numel()*t.element_size() for t in m.parameters()) for m in layers)
    cache=sum(t.numel()*t.element_size() for m in layers for t in m._cache.values())
    original=sum(m.original_energy or 0 for m in layers)
    retained=sum(m.retained_energy or 0 for m in layers)
    tiles=sum(m.ni*m.no for m in layers)
    size=model_tensor_bytes(model)
    return {"layers":len(layers),"backend":sorted(set(m.backend for m in layers)),
            "mean_k_weighted":sum(m.ni*m.no*m.k for m in layers)/tiles,
            "initial_retained_energy":retained/original if original else None,
            "original_projection_bytes":total,"packed_projection_bytes":stored,
            "projection_storage_ratio":total/max(1,stored),"expanded_cache_bytes":cache,
            "model_tensor_bytes":size,"model_and_execution_cache_bytes":size+cache}


def save09(model,tokenizer,recipe,metadata,folder):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=False)
    model.config.save_pretrained(folder)
    model.generation_config.save_pretrained(folder)
    tokenizer.save_pretrained(folder)
    meta={n:[m.original_energy,m.retained_energy,m.original_bytes] for n,m in model.named_modules()
            if isinstance(m,ColumnLinear)}
    topk_meta={n:[m.original_energy,m.retained_energy,m.proxy_energy,m.proxy_retained,m.original_bytes]
               for n,m in model.named_modules() if isinstance(m,ProfiledTopK)}
    torch.save({"recipe":asdict(recipe) if recipe else None,"metadata":metadata,
                "dtype":str(model.get_input_embeddings().weight.dtype).split(".")[-1],
                "state":model.state_dict(),"column_metadata":meta,"topk_metadata":topk_meta},folder/"aslm-v09.pt")


def load09(folder,device="cpu",backend=None):
    from transformers import AutoConfig,AutoModelForCausalLM,AutoTokenizer,GenerationConfig
    folder=Path(folder)
    cp=torch.load(folder/"aslm-v09.pt",map_location="cpu",weights_only=True)
    model=AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(folder),attn_implementation="sdpa")
    model=model.to(device=device,dtype=getattr(torch,cp["dtype"]))
    model.generation_config=GenerationConfig.from_pretrained(folder)
    recipe=None
    if cp["recipe"]:
        opts=dict(cp["recipe"])
        if backend is not None:
            opts["backend"]=backend
        elif torch.device(device).type=="cpu":
            opts["backend"]="reference"
        recipe=Recipe09(**opts)
        convert09(model,recipe)
        pack09(model)
    model.load_state_dict(cp["state"],strict=True)
    for n,v in cp["column_metadata"].items():
        m=model.get_submodule(n);m.original_energy,m.retained_energy,m.original_bytes=v
    for n,v in cp["topk_metadata"].items():
        m=model.get_submodule(n);m.original_energy,m.retained_energy,m.proxy_energy,m.proxy_retained,m.original_bytes=v
    return model.eval(),AutoTokenizer.from_pretrained(folder),recipe,cp["metadata"]
