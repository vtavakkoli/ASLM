"""Train selected spectral coefficients using CE, teacher KL and hidden-state MSE."""
import math
import time
import torch
from torch.nn import functional as F
from .v08 import layers08, basis_for
from .spectral import transform


def distill(teacher,student,batches,steps,lr=2e-4,temperature=2.,hidden_weight=.1,ce_weight=.2,
            persistent=False,progress=None):
    if steps==0:
        return []
    if not batches or temperature<=0 or lr<=0:
        raise ValueError("invalid distillation settings")
    params=[p for layer in layers08(student) for p in layer.parameters() if p.requires_grad]
    if not params:
        raise RuntimeError("no trainable spectral coefficients")
    opt=torch.optim.AdamW(params,lr=lr,weight_decay=0.)
    teacher.eval(); student.eval()
    history=[]; start=time.monotonic()
    for i in range(steps):
        ids=batches[i%len(batches)]
        with torch.no_grad():
            t=teacher(input_ids=ids,use_cache=False,output_hidden_states=hidden_weight>0)
        s=student(input_ids=ids,use_cache=False,output_hidden_states=hidden_weight>0)
        sl=s.logits[:,:-1].float(); tl=t.logits[:,:-1].float()
        logp=F.log_softmax(sl/temperature,dim=-1)
        prob=F.softmax(tl/temperature,dim=-1)
        kl=F.kl_div(logp,prob,reduction="none").sum(-1).mean()*temperature**2
        ce=F.cross_entropy(sl.reshape(-1,sl.shape[-1]),ids[:,1:].reshape(-1))
        hidden=sl.new_zeros(())
        if hidden_weight:
            # Match four equidistant stages; final norm is spatial for both.
            last=len(t.hidden_states)-1
            indices=sorted(set([last//4,last//2,3*last//4,last]))
            losses=[]
            for j in indices:
                sh=s.hidden_states[j].float()
                th=t.hidden_states[j].float()
                if persistent and j!=last:
                    sh=transform(sh,basis_for(8,sh.device).T)
                losses.append(F.mse_loss(sh,th)/(th.square().mean().clamp_min(1e-6)))
            hidden=torch.stack(losses).mean()
        loss=kl+ce_weight*ce+hidden_weight*hidden
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("nonfinite distillation loss")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params,1.0)
        opt.step()
        row={"step":i+1,"loss":float(loss.detach()),"kl":float(kl.detach()),
             "ce":float(ce.detach()),"hidden":float(hidden.detach())}
        history.append(row)
        if i==0 or (i+1)%10==0 or i+1==steps:
            elapsed=time.monotonic()-start
            print(f"Distill {i+1}/{steps} loss={row['loss']:.4f} KL={row['kl']:.4f} hidden={row['hidden']:.4f} ETA={elapsed/(i+1)*(steps-i-1):.0f}s",flush=True)
            if progress:
                progress(row)
    opt.zero_grad(set_to_none=True)
    return history
