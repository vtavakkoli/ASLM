"""SmolLM2 conversion: pretrained, spatially compatible ASLM spectral projections."""
from dataclasses import asdict, dataclass
from pathlib import Path
import math
import torch
from torch import nn
from torch.nn import functional as F
from .spectral import SpectralLinear


@dataclass(frozen=True)
class Recipe:
    tile: int = 8
    k: int = 32
    scope: str = "mlp"
    backend: str = "triton"
    quantize: bool = True
    prefill_gemm: bool = False

    def __post_init__(self):
        if not 1 <= self.tile <= 32 or not 1 <= self.k <= self.tile**2:
            raise ValueError("invalid tile or coefficient count")
        if self.scope not in ("mlp", "attention", "all"):
            raise ValueError("invalid conversion scope")
        if self.backend not in ("auto", "coo", "csr", "triton", "gemm"):
            raise ValueError("invalid backend")
        if self.backend == "triton" and not self.quantize:
            raise ValueError("packed Triton backend requires int8")


class ConvertedLinear(SpectralLinear):
    """Fixed top-K support derived from pretrained weights, not a random retrain."""
    @torch.no_grad()
    def __init__(self, linear, recipe):
        super().__init__(linear.in_features, linear.out_features, recipe.tile,
                         recipe.k, source_weight=linear.weight)
        self.in_features, self.out_features = linear.in_features, linear.out_features
        self.register_buffer("bias", None if linear.bias is None else linear.bias.detach().clone())
        self.original_energy = float(linear.weight.detach().float().square().sum())
        self.retained_energy = float(self.coeff.square().sum())
        self.original_weight_bytes = linear.weight.numel()*linear.weight.element_size()
        self.prefill_gemm = recipe.prefill_gemm
        self.freeze("coo" if recipe.backend == "gemm" else recipe.backend,
                    quantize=recipe.quantize)
        if recipe.backend == "gemm":
            self.backend = "gemm"

    def _dense_spectrum(self, count):
        key = ("gemm", count)
        if key not in self._cache:
            idx = self.packed_indices[..., :count].long()
            vals = self.packed_values[..., :count].float() * self.scales[..., None]
            s = vals.new_zeros((*idx.shape[:-1], self.tile**2))
            s.scatter_(-1, idx, vals)
            self._cache[key] = self._matrix(s).contiguous()
        return self._cache[key]

    def _compute(self, z, count):
        # Reference/optional prefill uses spectral-coordinate GEMM, never W reconstruction.
        if self.backend == "gemm" or (self.prefill_gemm and z.shape[0] > 1):
            return F.linear(z, self._dense_spectrum(count))
        return super()._compute(z, count)

    def forward(self, x):
        y = super().forward(x)
        return y if self.bias is None else y + self.bias.to(y.dtype)

    def runtime_bytes(self):
        stored = sum(t.numel()*t.element_size() for t in self.buffers())
        expanded = 0
        for p in self._cache.values():
            if isinstance(p, tuple):
                tensors = p
            elif p.layout == torch.sparse_coo:
                tensors = (p.indices(), p.values())
            elif p.layout == torch.sparse_csr:
                tensors = (p.crow_indices(), p.col_indices(), p.values())
            else:
                tensors = (p,)
            expanded += sum(t.numel()*t.element_size() for t in tensors)
        return {"stored_bytes": stored, "expanded_cache_bytes": expanded}


def eligible(name, scope):
    leaf = name.rsplit(".", 1)[-1]
    mlp = ".mlp." in name and leaf in {"gate_proj", "up_proj", "down_proj"}
    attn = ".self_attn." in name and leaf in {"q_proj", "k_proj", "v_proj", "o_proj"}
    return (mlp and scope in ("mlp", "all")) or (attn and scope in ("attention", "all"))


def model_tensor_bytes(model):
    return sum(t.numel()*t.element_size() for t in model.parameters()) + sum(
        t.numel()*t.element_size() for t in model.buffers())


def converted_layers(model):
    return [m for m in model.modules() if isinstance(m, ConvertedLinear)]


@torch.no_grad()
def convert_model(model, recipe, progress=None):
    """Replace supported Llama-style projections in-place; keep embeddings and head."""
    names = [name for name, m in model.named_modules()
             if isinstance(m, nn.Linear) and eligible(name, recipe.scope)]
    if not names:
        raise ValueError("No compatible Llama-style linear projections found")
    # Validate all shapes before mutating.
    for name in names:
        m = model.get_submodule(name)
        if m.in_features % recipe.tile or m.out_features % recipe.tile:
            raise ValueError(f"{name}: dimensions not divisible by tile")
    for i, name in enumerate(names, 1):
        parent, leaf = name.rsplit(".", 1)
        old = model.get_submodule(name)
        new = ConvertedLinear(old, recipe)
        setattr(model.get_submodule(parent), leaf, new)
        if progress and (i == 1 or i % 10 == 0 or i == len(names)):
            progress(i, len(names))
    return model.eval()


def storage_report(model):
    layers = converted_layers(model)
    energy = sum(m.original_energy for m in layers)
    original = sum(m.original_weight_bytes for m in layers)
    stored = sum(m.runtime_bytes()["stored_bytes"] for m in layers)
    caches = sum(m.runtime_bytes()["expanded_cache_bytes"] for m in layers)
    tensor_bytes = model_tensor_bytes(model)
    return {"converted_layers": len(layers), "retained_energy": sum(m.retained_energy for m in layers)/max(energy,1e-30),
            "original_projection_bytes": original, "packed_projection_bytes": stored,
            "expanded_cache_bytes": caches, "projection_storage_ratio": original/max(stored,1),
            "model_tensor_bytes": tensor_bytes, "model_and_execution_cache_bytes": tensor_bytes+caches}


def save_packed(model, tokenizer, recipe, folder, model_id):
    """Store ASLM tensors and recipe, not temporary expanded execution caches."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    model.config.save_pretrained(folder)
    model.generation_config.save_pretrained(folder)
    tokenizer.save_pretrained(folder)
    torch.save({"recipe": asdict(recipe), "base_model": model_id,
                "dtype": str(model.get_input_embeddings().weight.dtype).split(".")[-1],
                "layer_metadata": {n: [m.original_energy, m.retained_energy, m.original_weight_bytes]
                                   for n,m in model.named_modules() if isinstance(m,ConvertedLinear)},
                "state": model.state_dict()}, folder/"aslm.pt")


def load_packed(folder, device="cpu", backend=None):
    """Load a saved custom checkpoint through ASLM (not AutoModel.from_pretrained)."""
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, GenerationConfig
    folder = Path(folder)
    cp = torch.load(folder/"aslm.pt", map_location="cpu", weights_only=True)
    spec = dict(cp["recipe"])
    if backend is not None:
        spec["backend"] = backend
    elif str(device).startswith("cpu") and spec["backend"] in ("triton", "auto"):
        spec["backend"] = "coo"
    recipe = Recipe(**spec)
    cfg = AutoConfig.from_pretrained(folder, trust_remote_code=False)
    model = AutoModelForCausalLM.from_config(cfg).to(device=device, dtype=getattr(torch, cp.get("dtype", "float32")))
    model.generation_config = GenerationConfig.from_pretrained(folder)
    convert_model(model, recipe)
    model.load_state_dict(cp["state"], strict=True)
    for name, metadata in cp.get("layer_metadata", {}).items():
        layer=model.get_submodule(name)
        layer.original_energy, layer.retained_energy, layer.original_weight_bytes = metadata
    return model.eval(), AutoTokenizer.from_pretrained(folder, trust_remote_code=False)
