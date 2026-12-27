"""Numerical audit of CPU/CUDA selected operators and recurrent delta recurrence."""
import argparse
import json
import torch
from torch.nn import functional as F
from .v10 import CompactLinear,Recipe10
from .v11_ops import Packed11,Int8Linear11
from .v11_delta import delta_scan,delta_step_reference
from . import gpu11,cpu11
from .smol_benchmark import write_report


def cmp(a,b,mode,dtype,rtol=2e-4,atol=2e-5,approx=False):
    a,b=a.float(),b.float();e=(a-b).abs()
    finite=bool(torch.isfinite(a).all() and torch.isfinite(b).all())
    return {"mode":mode,"dtype":str(dtype),"passed":finite and (approx or bool(torch.allclose(a,b,rtol=rtol,atol=atol))),
            "max_abs":float(e.max()),"rmse":float(e.square().mean().sqrt())}


@torch.inference_mode()
def audit(device,threads):
    torch.manual_seed(113);torch.set_num_threads(threads);torch.set_float32_matmul_precision("highest")
    cuda=torch.device(device).type=="cuda"
    if cuda:gpu11.require()
    else:cpu11.library()
    modes=("cuda-gather","cuda-fused","int8") if cuda else ("cpu-native","int8")
    rows=[]
    for d in (torch.float32,torch.bfloat16):
        for n,m in ((32,48),(576,384),(1536,576)):
            for k in (24,32,64):
                for spectral in (False,True):
                    base=torch.nn.Linear(n,m,bias=True,device=device)
                    layer=CompactLinear(base,Recipe10(k,"all",False,True),from_dense=True)
                    layer.input_spectral=spectral;layer.eval().freeze(d);layer.to(dtype=d)
                    for mode in modes:
                        opt=Packed11(layer,mode)
                        for t in (1,9):
                            x=torch.randn(1,t,n,device=device,dtype=d)
                            eps=(.04,.025) if d==torch.bfloat16 else (2e-4,2e-5)
                            rows.append(cmp(layer(x),opt(x),f"{mode}-{n}x{m}-k{k}-spectral{spectral}-t{t}",d,*eps,approx=mode=="int8"))
        # Explicit dense int8 control uses actual quantized kernels.
        dense=torch.nn.Linear(128,96,device=device,dtype=d)
        opt=Int8Linear11(dense.weight,dense.bias)
        x=torch.randn(2,3,128,device=device,dtype=d)
        rows.append(cmp(dense(x),opt(x),"dense-int8-finite",d,approx=True))
    for r in (8,16,32,64):
        q,k,v=[torch.randn(2,3,17,r,device=device).float() for _ in range(3)]
        q=F.normalize(q,dim=-1);k=F.normalize(k,dim=-1)
        b=torch.rand(2,3,17,device=device);d=.90+.099*torch.rand(2,3,17,device=device)
        state=torch.randn(2,3,r,r,device=device)*.1
        ref=state;ys=[]
        for i in range(17):
            y,ref=delta_step_reference(q[:,:,i],k[:,:,i],v[:,:,i],b[:,:,i],d[:,:,i],ref);ys.append(y)
            if cuda:
                prior=state if i==0 else gpu_state
                gy,gpu_state=gpu11.delta_step(q[:,:,i],k[:,:,i],v[:,:,i],b[:,:,i],d[:,:,i],prior)
                rows.append(cmp(y,gy,f"delta-cuda-output-r{r}-t{i}",torch.float32,5e-4,5e-5))
                rows.append(cmp(ref,gpu_state,f"delta-cuda-state-r{r}-t{i}",torch.float32,5e-4,5e-5))
        for chunk in (1,4,8,32):
            a,last=delta_scan(q,k,v,b,d,state,chunk)
            rows.extend([cmp(torch.stack(ys,2),a,f"delta-chunk-output-r{r}-c{chunk}",torch.float32,5e-4,5e-5),
                         cmp(ref,last,f"delta-chunk-state-r{r}-c{chunk}",torch.float32,5e-4,5e-5)])
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--device",default="cpu");p.add_argument("--threads",type=int,default=4);p.add_argument("--output",required=True)
    a=p.parse_args()
    rows=audit(a.device,a.threads)
    failures=[x for x in rows if not x["passed"]]
    result={"version":"0.11","device":torch.device(a.device).type,"status":"completed","checks":len(rows),
            "failed":len(failures),"all_passed":not failures,"cpu_isa":cpu11.capability() if a.device=="cpu" else None,
            "notes":"INT8 finite-execution checks are not exactness; held-out quality evaluated separately.","rows":rows}
    write_report(a.output,result);print(json.dumps({k:v for k,v in result.items() if k!="rows"},indent=2))
    if failures:print(json.dumps(failures[:10],indent=2));raise SystemExit(1)


if __name__=="__main__":main()
