"""Independent full-prefix vs incremental audits, including per-layer drift."""
import math
import torch
from .v14_campaign import cache_audit, _relative_rms, _finite


@torch.no_grad()
def layer_trace(model,windows,device,audit):
    # Trace the first failing position; trace a continuation even if all pass.
    checks=audit["checks"]
    first=next((c for c in checks if not c["passed"]),checks[1])
    pos=first["position"];prefix=first["prefix_tokens"]
    x=windows[first["window"]][:,:pos+1].to(device)
    def capture(call):
        values={};hooks=[]
        def hook(name):
            def record(_,args,out):
                v=out[0] if isinstance(out,tuple) else out
                values[name]=v[:,-1].detach().float().clone()
            return record
        try:
            for i,b in enumerate(model.blocks):
                hooks.append(b.mixer.register_forward_hook(hook(f"{i+1:02d}-mixer")))
                hooks.append(b.register_forward_hook(hook(f"{i+1:02d}-block")))
            call()
            return values
        finally:
            for h in hooks:h.remove()
    ref=capture(lambda:model(x,logits_to_keep=1))
    out=model(x[:,:prefix],use_cache=True,logits_to_keep=1)
    if pos<prefix:
        got=capture(lambda:model(x[:,:prefix],use_cache=True,logits_to_keep=1))
    else:
        for j in range(prefix,pos):
            out=model(x[:,j:j+1],use_cache=True,past_key_values=out.past_key_values,logits_to_keep=1)
        got=capture(lambda:model(x[:,pos:pos+1],use_cache=True,past_key_values=out.past_key_values,logits_to_keep=1))
    rows=[{"module":name,"rms_relative":_finite(_relative_rms(r,got[name])),
           "max_abs":_finite(float((r-got[name]).abs().max()))} for name,r in ref.items()]
    first_bad=next((r for r in rows if r["rms_relative"] is None or r["rms_relative"]>audit["rms_limit"]),None)
    return {"window":first["window"],"position":pos,"first_module_above_logit_rms_limit":first_bad,"layers":rows}


@torch.no_grad()
def dual_audit(model,windows,device,deployment_dtype=torch.bfloat16):
    result={}
    name=str(deployment_dtype).split(".")[-1]
    if deployment_dtype not in (torch.bfloat16,torch.float16):raise ValueError("expected deployment precision")
    for name,dtype in (("float32",torch.float32),(name,deployment_dtype)):
        model.to(device=device,dtype=dtype).eval()
        audit=cache_audit(model,windows,device,dtype)
        audit["trace"]=layer_trace(model,windows,device,audit)
        # Compare mixed-size continuation, not just a one-token update.
        x=windows[0][:,:12].to(device)
        ref=model(x,logits_to_keep=4).logits
        a=model(x[:,:8],use_cache=True,logits_to_keep=1)
        b=model(x[:,8:],use_cache=True,past_key_values=a.past_key_values,logits_to_keep=4)
        rms=_relative_rms(ref,b.logits)
        audit["chunk_continuation"]={"relative_rms":_finite(rms),
            "passed":math.isfinite(rms) and rms<=audit["rms_limit"]}
        audit["passed"]=audit["passed"] and audit["chunk_continuation"]["passed"]
        audit["delta_state_fp32"]=all(t.dtype==torch.float32 for block,t in zip(model.blocks,b.past_key_values.states) if not block.global_attention)
        audit["passed"]=audit["passed"] and audit["delta_state_fp32"]
        result[name]=audit
        print(f"V191 {name} gate: {audit['passed']}; chunk RMS={rms:.6g}",flush=True)
    return {"passed":all(a["passed"] for a in result.values()),"precisions":result}
