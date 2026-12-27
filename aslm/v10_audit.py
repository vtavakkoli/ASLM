"""Numerical audit of V0.9 progressive kernels and V0.10 compact GEMMs.

Compare the packed operator (not unquantized original) at each requested
budget. CUDA cases exercise fixed, forced-full dynamic and mixed row budgets.
An optional V0.9 saved checkpoint audits its actual projection tensors.
"""
import argparse
import json
import torch
from torch.nn import functional as F
from .v09 import Recipe09, ColumnLinear, load09
from .v10 import CompactLinear, Recipe10
from .v08 import basis_for
from .spectral import transform
from . import gpu09
from .smol_benchmark import write_report


def comparison(a,b,rtol,atol,**meta):
    a,b=a.float(),b.float()
    err=(a-b).abs()
    return {**meta,"passed":bool(torch.isfinite(a).all() and torch.isfinite(b).all()
                                and torch.allclose(a,b,rtol=rtol,atol=atol)),
            "max_abs":float(err.max()),"rmse":float(err.square().mean().sqrt()),
            "rtol":rtol,"atol":atol}


@torch.inference_mode()
def audit_columns(l,device,name):
    n,m,c=l.in_features,l.out_features,l.c
    rows=[]
    for dtype in (torch.float32,torch.bfloat16):
        z=torch.randn(5,n,device=device).to(dtype)
        budgets=torch.tensor([min(2,c),max(min(2,c),c-1),c,min(2,c),c],
                             dtype=torch.int32,device=device)
        full=torch.full_like(budgets,c)
        # Compare reference row budgets directly, independent of routing.
        for mode,bs in (("fixed",None),("dynamic-full",full),("dynamic-mixed",budgets)):
            use=[c]*len(z) if bs is None else bs.tolist()
            expected=torch.cat([F.linear(x[None].float(),l.spectrum(k)) for x,k in zip(z,use)])
            if str(device).startswith("cuda"):
                for inverse in (False,True):
                    actual=gpu09.columns_mm(z,l.indices,l.codes,l.scales,l.basis,m,inverse,bs)
                    ref=transform(expected,l.basis.T) if inverse else expected
                    rows.append(comparison(actual,ref,2e-3,3e-4,layer=name,shape=[m,n],k=c*8,
                                           codec=str(l.codes.dtype),activation=str(dtype),mode=mode,inverse=inverse))
            else:
                actual=l.reference_mm(z,bs)
                rows.append(comparison(actual,expected,2e-3,3e-4,layer=name,shape=[m,n],k=c*8,
                                       codec=str(l.codes.dtype),activation=str(dtype),mode=mode,inverse=False))
        if l.progressive_tol is not None:
            b=l.route(z)
            actual=l.reference_mm(z,b) if not str(device).startswith("cuda") else gpu09.columns_mm(z,l.indices,l.codes,l.scales,l.basis,m,False,b)
            expect=torch.cat([F.linear(x[None].float(),l.spectrum(k)) for x,k in zip(z,b.tolist())])
            rows.append(comparison(actual,expect,2e-3,3e-4,layer=name,shape=[m,n],k=c*8,
                                   codec=str(l.codes.dtype),activation=str(dtype),mode="actual-router",budgets=b.tolist()))
            # Bound in exact arithmetic, allowing slight FP32 rounding.
            bound=(z.float().abs()@l.tail_norms.T).gather(1,(b.long()-min(2,c))[:,None])[:,0]
            actual_error=(F.linear(z.float(),l.spectrum())-expect).norm(dim=-1)
            rows.append({"layer":name,"mode":"omitted-column-bound","activation":str(dtype),
                         "passed":bool((actual_error<=bound+1e-3).all()),
                         "max_bound_violation":float((actual_error-bound).max())})
        l._cache.clear()
    return rows


@torch.inference_mode()
def audit_compact(device):
    rows=[]
    for n,m in ((32,48),(128,512),(512,128)):
        for k in (32,48,64):
            dense=torch.nn.Linear(n,m,bias=True,device=device)
            layer=CompactLinear(dense,Recipe10(k,"mlp",False,False),from_dense=True).eval()
            x=torch.randn(7,n,device=device)
            expected=layer(x)
            if k==64:
                rows.append(comparison(expected,dense(x),1e-4,1e-5,mode="compact-full-rank",shape=[m,n],k=k))
            # Compare reduced tier to the explicitly selected coefficient columns.
            c=layer.c;half=max(1,c//2)
            idx=layer.support()[:,:half]
            z=transform(x,layer.basis).reshape(-1,layer.ni,8)
            nz=z.gather(-1,idx[None].expand(len(x),-1,-1)).reshape(len(x),-1)
            w=layer.weight.reshape(m,layer.ni,c)[...,:half].reshape(m,-1)
            reduced=transform(F.linear(nz,w),layer.basis.T)+layer.bias
            layer.freeze(torch.float32)
            rows.append(comparison(layer(x),expected,1e-4,1e-5,mode="compact-frozen",shape=[m,n],k=k))
            layer.set_tier(half)
            rows.append(comparison(layer(x),reduced,1e-4,1e-5,mode="compact-reduced",shape=[m,n],k=k))
            layer.set_tier(c)
            layer.to(dtype=torch.bfloat16)
            rows.append(comparison(layer(x.bfloat16()),expected,4e-2,2e-2,mode="compact-bfloat16",shape=[m,n],k=k))
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",default="cuda:0")
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--checkpoint",help="optional saved V0.9 column checkpoint")
    p.add_argument("--max-layers",type=int,default=0,help="0=all saved column layers")
    p.add_argument("--output",required=True)
    a=p.parse_args()
    torch.manual_seed(27);torch.set_num_threads(a.threads)
    torch.set_float32_matmul_precision("highest")
    cuda=torch.device(a.device).type=="cuda"
    if cuda and not(torch.cuda.is_available() and gpu09.available()):
        p.error("CUDA audit requires CUDA and Triton")
    rows=[]
    for n,m in ((32,48),(128,512),(512,128),(576,1536)):
        for k in (16,24,32,40,48,56,64):
            for codec in ("int8","bfloat16","float32"):
                r=Recipe09(k=k,codec=codec,backend="cuda" if cuda else "reference",
                           activation_dtype="float32",progressive_tol=.4)
                l=ColumnLinear(torch.nn.Linear(n,m,bias=False,device=a.device),r)
                l.pack()
                rows.extend(audit_columns(l,a.device,"synthetic"))
        print(f"V0.9 audit shape {m}x{n} complete",flush=True)
    rows.extend(audit_compact(a.device))
    if a.checkpoint:
        model,_,_,_=load09(a.checkpoint,a.device,"cuda" if cuda else "reference")
        layers=[(n,m) for n,m in model.named_modules() if isinstance(m,ColumnLinear)]
        if not layers:
            p.error("checkpoint has no V0.9 column projections")
        for i,(name,l) in enumerate(layers[:a.max_layers or None],1):
            rows.extend(audit_columns(l,a.device,name))
            print(f"Checkpoint layer {i}/{min(len(layers),a.max_layers or len(layers))}",flush=True)
    failures=[x for x in rows if not x["passed"]]
    report={"version":"0.10","status":"completed","device":torch.device(a.device).type,
            "cuda_audited":cuda,"scope":"packed layer parity; not full-model equivalence",
            "checks":len(rows),"failed":len(failures),"all_passed":not failures,"rows":rows}
    write_report(a.output,report)
    print(json.dumps({k:v for k,v in report.items() if k!="rows"},indent=2),flush=True)
    if failures:
        print(json.dumps(failures[:5],indent=2),flush=True)
        raise SystemExit(1)


if __name__=="__main__":
    main()
