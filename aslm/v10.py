"""Native shared-input spectral projections; compact GEMM inference on CPU/CUDA.

Unlike V0.9 per-output-tile columns, each projection shares an ordered
column support across all output rows. No expanded dense spatial matrix is
needed at inference. The output DCT is folded into the compact weight.
"""
from dataclasses import dataclass,asdict
import copy
import math
import torch
from torch import nn
from torch.nn import functional as F
from .v08 import basis_for,matrix_to_tiles
from .spectral import transform
from .smol import eligible,model_tensor_bytes

MODELS={"smol":"HuggingFaceTB/SmolLM2-135M","qwen":"Qwen/Qwen3.5-0.8B"}


@dataclass(frozen=True)
class Recipe10:
    k:int=32
    scope:str="all"
    learned:bool=True
    residual:bool=True
    temperature:float=0.5
    def __post_init__(self):
        if self.k not in range(8,65,8) or self.scope not in ("all","mlp"):
            raise ValueError("K must be a multiple of 8, scope all/mlp")
        if self.temperature<=0:
            raise ValueError("positive selection temperature")
        if self.residual and self.scope!="all":
            raise ValueError("spectral residual requires all Llama projections")


def recipe_for(family,k,learned=True,pretrained=False):
    if family not in MODELS:
        raise ValueError("unknown model family")
    return Recipe10(k,"all" if family=="smol" and not pretrained else "mlp",
                    learned, family=="smol" and not pretrained)


class CompactLinear(nn.Module):
    """Learned per-input-tile frequency selection and compact spectral weights.

    Training uses hard top-k forward with a sequential masked-softmax STE
    backward. Scores are shared across output rows, so training stores only
    M*N*K/64 coefficient values (plus N routing scores), not a dense bank.
    """
    def __init__(self,linear,r,name="",from_dense=False):
        super().__init__()
        self.n,self.m=linear.in_features,linear.out_features
        if self.n%8 or self.m%8:
            raise ValueError("projection sizes must be divisible by 8")
        self.ni,self.no=self.n//8,self.m//8
        self.c=r.k//8
        self.learned=r.learned
        self.temperature=r.temperature
        leaf=name.rsplit(".",1)[-1]
        self.input_spectral=r.residual and leaf in ("q_proj","k_proj","v_proj","gate_proj","up_proj")
        self.output_spectral=r.residual and leaf in ("o_proj","down_proj")
        self.register_buffer("basis",basis_for(8,linear.weight.device))
        with torch.no_grad():
            if from_dense:
                s=matrix_to_tiles(linear.weight.detach(),self.basis).reshape(self.no,self.ni,8,8)
                score=s.square().sum((0,2))
                idx=score.topk(self.c,dim=-1,sorted=True).indices
                v=s.gather(-1,idx[None,:,None,:].expand(self.no,self.ni,8,self.c))
                v=v.permute(0,2,1,3).reshape(self.m,self.ni*self.c).contiguous()
            else:
                score=torch.rand(self.ni,8,device=linear.weight.device)*.1
                v=torch.empty(self.m,self.ni*self.c,device=linear.weight.device,dtype=torch.float32)
                v.normal_(std=.02*math.sqrt(8/self.c))
            self.weight=nn.Parameter(v)
            if r.learned:
                self.scores=nn.Parameter(score.float())
            else:
                self.register_buffer("scores",score.float())
            b=linear.bias
            self.bias=nn.Parameter(b.detach().clone().float()) if b is not None else None
        self.frozen=False
        self._active=self.c
        self._cache=None

    def support(self):
        return self.scores.topk(self.c,dim=-1,sorted=True).indices

    def train_input(self,x):
        z=x.reshape(-1,self.ni,8)
        if not self.input_spectral:
            z=F.linear(z.float(),self.basis.float())
        idx=self.support()
        hard=F.one_hot(idx,8).float()
        if self.learned and self.training:
            previous=hard.cumsum(1)-hard
            soft=(self.scores[:,None,:].expand(-1,self.c,-1)/self.temperature).masked_fill(previous.bool(),-1e9).softmax(-1)
            select=hard+(soft-soft.detach())
            z=torch.bmm(z.transpose(0,1),select.to(z.dtype).transpose(1,2)).transpose(0,1)
        else:
            z=z.gather(-1,idx[None].expand(z.shape[0],-1,-1))
        return z.reshape(-1,self.ni*self.c)

    @torch.no_grad()
    def freeze(self,dtype=torch.float32):
        if self.frozen:
            return self
        idx=self.support().detach()
        # D_out^T S_selected: still compact, directly produces spatial outputs.
        w=self.weight.detach().float()
        if not self.output_spectral:
            w=(self.basis.float().T @ w.reshape(self.no,8,-1)).reshape(self.m,-1)
        self.register_buffer("packed",w.to(dtype).contiguous())
        self.register_buffer("indices",idx.to(torch.int64).contiguous())
        # Keep basis in the chosen arithmetic dtype; one transform per input.
        del self.weight
        del self.scores
        self.frozen=True
        self._cache=None
        return self

    def _apply(self,fn,recurse=True):
        self._cache=None
        return super()._apply(fn,recurse)

    @torch.no_grad()
    def set_tier(self,c):
        if not self.frozen or not 1<=c<=self.c:
            raise ValueError("tier requires a frozen projection and valid column count")
        self._active=c

    def prepare(self):
        c=self._active
        if self._cache is None or self._cache[0]!=c:
            idx=self.indices[:,:c]
            # Full cap aliases packed storage; reduced tier materializes only
            # the smaller contiguous weight, never a full spatial weight.
            w=self.packed if c==self.c else self.packed.reshape(self.m,self.ni,self.c)[...,:c].reshape(self.m,-1).contiguous()
            flat=(idx+torch.arange(self.ni,device=idx.device)[:,None]*8).flatten()
            b=self.basis[idx].to(self.packed.dtype).transpose(-1,-2).contiguous()
            self._cache=(c,w,flat,b)
        return self._cache

    def forward(self,x):
        shape=x.shape
        if not self.frozen:
            z=self.train_input(x)
            y=F.linear(z,self.weight)
            if not self.output_spectral:
                y=transform(y,self.basis.float().T)
        else:
            c,w,flat,b=self.prepare()
            if self.input_spectral:
                z=x.reshape(-1,self.n).index_select(-1,flat).to(w.dtype)
            else:
                z=x.reshape(-1,self.ni,8).to(w.dtype)
                z=torch.bmm(z.transpose(0,1),b).transpose(0,1).reshape(-1,self.ni*c)
            y=F.linear(z,w)
        y=y.reshape(*shape[:-1],self.m).to(x.dtype)
        return y if self.bias is None else y+self.bias.to(y.dtype)


def projection_names(model,r):
    return [n for n,m in model.named_modules() if isinstance(m,nn.Linear) and eligible(n,r.scope)]


def convert10(model,r,from_dense=False):
    if r.residual and model.config.model_type!="llama":
        raise ValueError("persistent native residual only supported for Llama; Qwen uses spectral MLPs")
    names=projection_names(model,r)
    if not names:
        raise ValueError("no compatible projection modules")
    for n in names:
        old=model.get_submodule(n)
        parent,leaf=n.rsplit(".",1)
        setattr(model.get_submodule(parent),leaf,CompactLinear(old,r,n,from_dense))
    # Native residual embeddings and norms start random and learn in spectral
    # coordinates, like V0.9. Pretrained conversion instead preserves spatial residuals.
    return model


def layers10(model):
    return [m for m in model.modules() if isinstance(m,CompactLinear)]


def freeze10(model,dtype):
    for m in layers10(model):
        m.freeze(dtype)
    return model.eval()


def set_tier10(model,fraction):
    if not 0<fraction<=1:
        raise ValueError("tier fraction must be in (0,1]")
    for m in layers10(model):
        m.set_tier(max(1,math.ceil(m.c*fraction)))


def storage10(model):
    extra=0
    for m in layers10(model):
        if m._cache is not None:
            _,w,i,b=m._cache
            extra+=i.numel()*i.element_size()+b.numel()*b.element_size()
            if w.data_ptr()!=m.packed.data_ptr():
                extra+=w.numel()*w.element_size()
    total=model_tensor_bytes(model)
    return {"model_tensor_bytes":total,"additional_tier_cache_bytes":extra,
            "model_and_execution_cache_bytes":total+extra,
            "spectral_layers":len(layers10(model))}


def source_config(family,tiny=False):
    from transformers import AutoConfig
    cfg=AutoConfig.from_pretrained(MODELS[family],trust_remote_code=False)
    if family=="qwen" and getattr(cfg,"model_type","")=="qwen3_5":
        cfg=cfg.get_text_config()
    expected="llama" if family=="smol" else "qwen3_5_text"
    if cfg.model_type!=expected:
        raise ValueError(f"{family}: expected {expected}, got {cfg.model_type}")
    if tiny:
        cfg.hidden_size=64;cfg.intermediate_size=128;cfg.num_hidden_layers=2
        cfg.num_attention_heads=4;cfg.num_key_value_heads=2
        cfg.head_dim=16
        if family=="qwen":
            cfg.layer_types=["linear_attention","full_attention"]
            cfg.linear_num_key_heads=2;cfg.linear_num_value_heads=2
            cfg.linear_key_head_dim=16;cfg.linear_value_head_dim=16
            cfg.linear_conv_kernel_dim=4
    return cfg


def model_from_config(cfg):
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM.from_config(cfg,attn_implementation="sdpa",trust_remote_code=False,dtype=torch.float32)


def count(model):
    return sum(p.numel() for p in model.parameters())


def dense_match(full,r):
    """Keep depth/hidden size/attention/vocab; choose ordinary FFN width.

    Count actual named matrices (incl learned score parameters); verify the
    instantiated control separately. No inactive padding parameters.
    """
    full_n=count(full); reduction=0; mlp_n=0
    for name in projection_names(full,r):
        m=full.get_submodule(name)
        n=m.in_features*m.out_features
        reduction+=n-n*r.k//64-(m.in_features if r.learned else 0)
        if ".mlp." in name:
            mlp_n+=n
    target=full_n-reduction
    cfg=copy.deepcopy(full.config)
    slope=mlp_n/cfg.intermediate_size
    if slope<=0:
        raise ValueError("no MLP params for matching")
    ideal=cfg.intermediate_size-reduction/slope
    if ideal<8:
        raise ValueError("matched control cannot preserve backbone at this K")
    cfg.intermediate_size=max(8,round(ideal/8)*8)
    return cfg,target


def build10(family,variant,k,seed,tiny=False):
    """Create true random weights, not a loaded pretrained teacher."""
    torch.manual_seed(seed)
    cfg=source_config(family,tiny)
    full=model_from_config(cfg)
    # Same target for fixed/learned compares (small score count difference).
    r=recipe_for(family,k,learned=True)
    matched,target=dense_match(full,r)
    original=count(full)
    if variant=="dense-matched":
        del full
        torch.manual_seed(seed)
        model=model_from_config(matched)
        recipe=None
    elif variant=="dense-full":
        model=full;recipe=None
    elif variant in ("native-learned","native-fixed"):
        recipe=recipe_for(family,k,variant=="native-learned")
        model=convert10(full,recipe)
    else:
        raise ValueError("unknown native training variant")
    observed=count(model)
    if variant=="dense-matched" and abs(observed-target)/target>.01:
        raise RuntimeError(f"matched dense parameter error exceeds 1%: {observed} vs {target}")
    return model,recipe,{"original_dense_parameters":original,"target_native_parameters":target,
                         "trainable_parameters":observed,"intermediate_size":model.config.intermediate_size}
