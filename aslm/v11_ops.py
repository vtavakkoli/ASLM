"""Frozen V0.10 compact weights: native CPU/CUDA input selection and real INT8 GEMM."""
import math
import statistics
import time
import torch
from torch import nn
from torch.nn import functional as F
from .v10 import CompactLinear
from .smol import eligible
from . import cpu11,gpu11


class Int8Linear11(nn.Module):
    """CPU quantized linear_dynamic or CUDA integer GEMM with row scales.

    No persistent float copy. CPU backend packing is opaque; report logical
    quantized payload separately, not as measured peak process memory.
    """
    def __init__(self,w,bias=None):
        super().__init__()
        self.in_features=w.shape[1];self.out_features=w.shape[0]
        self.device_type=w.device.type
        w=w.detach().float()
        scale=w.abs().amax(dim=1).clamp_min(1e-8)/127.
        self.register_buffer("bias",None if bias is None else bias.detach().float())
        self.logical_packed_bytes=0
        if self.device_type=="cpu":
            engines=torch.backends.quantized.supported_engines
            engine=next((x for x in ("x86","fbgemm","onednn") if x in engines),None)
            if engine is None:
                raise RuntimeError("no CPU dynamic INT8 backend")
            torch.backends.quantized.engine=engine
            self.engine=engine
            zero=torch.zeros(len(w),dtype=torch.int64)
            q=torch.quantize_per_channel(w,scale,zero,0,torch.qint8)
            self.packed=torch.ops.quantized.linear_prepack(q,self.bias)
            self.logical_packed_bytes=q.numel()+scale.numel()*scale.element_size()+zero.numel()*zero.element_size()
        elif self.device_type=="cuda":
            if not hasattr(torch,"_int_mm") or self.out_features%8:
                raise RuntimeError("CUDA INT8 requires torch._int_mm and aligned outputs")
            self.engine="torch._int_mm"
            self.padded_in_features=math.ceil(self.in_features/8)*8
            q=(w/scale[:,None]).round().clamp(-127,127).to(torch.int8)
            if self.padded_in_features>self.in_features:q=F.pad(q,(0,self.padded_in_features-self.in_features))
            self.register_buffer("weight_t",q.T.contiguous())
            self.register_buffer("scale",scale)
        else:
            raise ValueError("INT8 backend requires CPU/CUDA")

    def forward(self,x):
        shape=x.shape;x=x.reshape(-1,self.in_features)
        if self.device_type=="cpu":
            y=torch.ops.quantized.linear_dynamic(x.float(),self.packed,True)
        else:
            z=x.float()
            scale=z.abs().amax(-1,keepdim=True).clamp_min(1e-8)/127.
            q=(z/scale).round().clamp(-127,127).to(torch.int8).contiguous()
            # cuBLAS integer GEMM prefers aligned row count; pad only the
            # activation, not the weight, and never time a fake dequant GEMM.
            rows=len(q);padded=max(32,math.ceil(rows/8)*8)
            if padded>rows or self.padded_in_features>self.in_features:
                q=F.pad(q,(0,self.padded_in_features-self.in_features,0,padded-rows))
            acc=torch._int_mm(q,self.weight_t)[:rows]
            y=acc.float()*scale*self.scale[None,:]
            if self.bias is not None:y=y+self.bias
        return y.to(x.dtype).reshape(*shape[:-1],self.out_features)


class Packed11(nn.Module):
    def __init__(self,src,backend):
        super().__init__()
        if not src.frozen or src._active!=src.c:
            raise ValueError("V0.11 optimizes full-cap frozen projections only")
        self.n,self.m,self.ni,self.c=src.n,src.m,src.ni,src.c
        self.spectral=src.input_spectral;self.backend=backend
        self.in_features,self.out_features=self.n,self.m
        c,w,flat,b=src.prepare()
        self.register_buffer("index",flat.to(torch.int32).contiguous())
        # Store only selected basis rows, in the original inference dtype.
        self.register_buffer("basis",b.transpose(-1,-2).contiguous())
        self.register_buffer("bias",None if src.bias is None else src.bias.detach())
        self.quant=None
        if backend=="int8":
            self.quant=Int8Linear11(w)
            self.register_buffer("weight",None)
        else:
            self.register_buffer("weight",w)
        if backend=="cpu-native":
            self.register_buffer("basis32",self.basis.float().contiguous())
            self.native_isa=cpu11.capability()
        if backend in ("cuda-gather","cuda-fused"):
            gpu11.require()
        if backend=="cpu-native" and w.device.type!="cpu" or backend.startswith("cuda-") and w.device.type!="cuda":
            raise ValueError("operator/backend device mismatch")

    def select_reference(self,x):
        x=x.reshape(-1,self.n)
        if self.spectral:
            return x.index_select(-1,self.index)
        b=self.basis.transpose(-1,-2)
        return torch.bmm(x.reshape(-1,self.ni,8).transpose(0,1),b).transpose(0,1).reshape(-1,self.ni*self.c)

    def select(self,x):
        x=x.reshape(-1,self.n).to(self.basis.dtype)
        if self.backend=="cpu-native":
            return cpu11.selected(x,self.index,self.basis32,self.ni,self.c,self.spectral)
        if self.backend.startswith("cuda-"):
            return gpu11.selected(x,self.index,self.basis,self.ni,self.c,self.spectral)
        return self.select_reference(x)

    def multiply(self,z):
        return self.quant(z) if self.quant is not None else F.linear(z,self.weight)

    def forward(self,x):
        shape=x.shape
        if self.backend=="cuda-fused" and x.numel()==self.n:
            y=gpu11.fused_matvec(x.to(self.weight.dtype),self.index,self.basis,self.weight,self.ni,self.c,self.spectral)
        else:
            y=self.multiply(self.select(x))
        y=y.reshape(*shape[:-1],self.m).to(x.dtype)
        return y if self.bias is None else y+self.bias.to(y.dtype)


def projection_modules(model,variant):
    compact=[(n,m) for n,m in model.named_modules() if isinstance(m,CompactLinear)]
    if compact:return compact
    return [(n,m) for n,m in model.named_modules() if isinstance(m,nn.Linear) and (eligible(n,"all") or (".mixer." in n and n.rsplit(".",1)[-1] in ("q_proj","k_proj","v_proj","o_proj")))]


def _timed(fn,device,repeats=20):
    for _ in range(3):fn()
    if device.type=="cuda":
        torch.cuda.synchronize(device)
        start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(repeats):fn()
        end.record();end.synchronize()
        return start.elapsed_time(end)/repeats
    t=time.perf_counter()
    for _ in range(repeats):fn()
    return (time.perf_counter()-t)*1000/repeats


@torch.inference_mode()
def profile_layer(src,new,device,dtype):
    rows=[]
    for t in (1,32,128):
        n=src.n if isinstance(src,CompactLinear) else src.in_features
        x=torch.randn((1,t,n),device=device,dtype=dtype)
        record={"tokens":t,"baseline_total_ms":_timed(lambda:src(x),device)}
        if isinstance(src,CompactLinear):
            c,w,idx,b=src.prepare()
            def select0():
                if src.input_spectral:return x.reshape(-1,src.n).index_select(-1,idx)
                return torch.bmm(x.reshape(-1,src.ni,8).transpose(0,1),b).transpose(0,1).reshape(-1,src.ni*c)
            z=select0()
            record.update({"baseline_select_ms":_timed(select0,device),
                           "baseline_gemm_ms":_timed(lambda:F.linear(z,w),device)})
        if new is not src:
            record["optimized_total_ms"]=_timed(lambda:new(x),device)
            if isinstance(new,Packed11):
                z=new.select(x)
                record.update({"optimized_select_ms":_timed(lambda:new.select(x),device),
                               "optimized_gemm_ms":_timed(lambda:new.multiply(z),device),
                               "single_token_fused":new.backend=="cuda-fused" and t==1})
        rows.append(record)
    return rows


@torch.inference_mode()
def optimize(model,backend,variant,device,dtype,profile=False):
    """Audit every replaced layer; profile representative geometry separately."""
    if backend not in ("reference","cpu-native","cuda-gather","cuda-fused","int8"):
        raise ValueError("invalid backend")
    layers=projection_modules(model,variant)
    if not layers:raise ValueError("no eligible projections")
    compact=isinstance(layers[0][1],CompactLinear)
    if not compact and backend not in ("reference","int8"):
        raise ValueError("spectral backend requires a native spectral checkpoint")
    audits=[];profiles=[];seen=set()
    for i,(name,src) in enumerate(layers):
        if backend=="reference":new=src
        elif compact:new=Packed11(src,backend)
        else:new=Int8Linear11(src.weight,src.bias)
        if new is not src:
            n=src.n if compact else src.in_features
            # Single-token and multi-token selected-input parity; INT8 is
            # approximate and must pass held-out quality checks separately.
            for t in (1,4):
                x=torch.randn((1,t,n),device=device,dtype=dtype)
                a,b=src(x).float(),new(x).float()
                e=(a-b).abs();tol=(.04,.025) if dtype==torch.bfloat16 else (2e-4,2e-5)
                finite=bool(torch.isfinite(a).all() and torch.isfinite(b).all())
                passed=finite and (backend=="int8" or torch.allclose(a,b,rtol=tol[0],atol=tol[1]))
                audits.append({"layer":name,"tokens":t,"passed":bool(passed),
                               "max_abs":float(e.max()),"rmse":float(e.square().mean().sqrt())})
            parent,leaf=name.rsplit(".",1)
            setattr(model.get_submodule(parent),leaf,new)
        shape=(name.rsplit(".",1)[-1],getattr(src,"n",getattr(src,"in_features",0)),
               getattr(src,"m",getattr(src,"out_features",0)))
        if profile and shape not in seen and len(seen)<8:
            seen.add(shape);profiles.append({"layer":name,"shape":list(shape[1:]),
                                           "timings":profile_layer(src,new,torch.device(device),dtype)})
        if (i+1)%30==0 or i+1==len(layers):
            print(f"Operator {i+1}/{len(layers)} {backend}",flush=True)
    model.eval()
    payload=sum(m.logical_packed_bytes for m in model.modules() if isinstance(m,Int8Linear11))
    return {"backend":backend,"layers":len(layers),"audit_scope":"packed-layer finite/parity; INT8 approximation",
            "checks":len(audits),"failures":sum(not r["passed"] for r in audits),"rows":audits,
            "profile":profiles,"cpu_isa":cpu11.capability() if backend=="cpu-native" else None,
            "opaque_cpu_int8_payload_bytes_estimate":payload,
            "integer_backend":next((m.engine for m in model.modules() if isinstance(m,Int8Linear11)),None)}
