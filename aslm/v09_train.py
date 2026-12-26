"""Matched optimizer, data order and loss for dense/spectral training controls."""
import time
import torch
from torch.nn import functional as F
from .v09 import ColumnLinear, layers09
from .v08 import basis_for, names_for
from .spectral import transform


def select_dense_parameters(model,recipe):
    names=names_for(model,recipe)
    for p in model.parameters():
        p.requires_grad_(False)
    for n in names:
        for p in model.get_submodule(n).parameters():
            p.requires_grad_(True)
    return model


def train09(student,batches,steps,lr,teacher=None,temperature=2.,hidden_weight=.1,
            ce_weight=.2,persistent=False,nested=False,progress=None,label="Train"):
    """When teacher is None, train with CE only (native and dense scratch)."""
    if steps==0:
        return {"steps":0,"tokens":0,"history":[],"seconds":0.}
    if not batches or min(lr,temperature)<=0:
        raise ValueError("invalid training setup")
    params=[p for p in student.parameters() if p.requires_grad]
    if not params:
        raise ValueError("no trainable parameters")
    student.train(teacher is None)
    if teacher is not None:
        teacher.eval();student.eval()
    # FP32 optimizer state/master weights for low-precision parameters.
    # This avoids using BF16 Adam moments for dense controls while the
    # spectral coefficients retain FP32 moments.
    masters=[p if p.dtype==torch.float32 else torch.nn.Parameter(p.detach().float()) for p in params]
    opt=torch.optim.AdamW(masters,lr=lr,weight_decay=0.)
    col_layers=[m for m in layers09(student) if isinstance(m,ColumnLinear)]
    history=[];tokens=0;start=time.monotonic()
    for i in range(steps):
        ids=batches[i%len(batches)]
        if nested:
            # Alternate the full cap with rotating lower tiers. The retained
            # index ordering is fixed; every group receives full-cap updates.
            for m in col_layers:
                m.train_cols=m.c if i%2==0 else min(m.c,2+(i//2)%max(1,m.c-1))
        if teacher is not None:
            with torch.no_grad():
                t=teacher(input_ids=ids,use_cache=False,output_hidden_states=hidden_weight>0)
        s=student(input_ids=ids,use_cache=False,output_hidden_states=teacher is not None and hidden_weight>0)
        sl=s.logits[:,:-1].float()
        ce=F.cross_entropy(sl.reshape(-1,sl.shape[-1]),ids[:,1:].reshape(-1))
        kl=ce.new_zeros(());hidden=ce.new_zeros(())
        if teacher is not None:
            tl=t.logits[:,:-1].float()
            kl=F.kl_div(F.log_softmax(sl/temperature,dim=-1),F.softmax(tl/temperature,dim=-1),
                        reduction="none").sum(-1).mean()*temperature**2
            if hidden_weight:
                last=len(t.hidden_states)-1
                losses=[]
                for j in sorted({last//4,last//2,3*last//4,last}):
                    sh=s.hidden_states[j].float();th=t.hidden_states[j].float()
                    if persistent and j!=last:
                        sh=transform(sh,basis_for(8,sh.device).T)
                    losses.append(F.mse_loss(sh,th)/th.square().mean().clamp_min(1e-6))
                hidden=torch.stack(losses).mean()
            loss=kl+ce_weight*ce+hidden_weight*hidden
        else:
            loss=ce
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("nonfinite training loss")
        student.zero_grad(set_to_none=True)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        for p,m in zip(params,masters):
            if m is not p:
                m.grad=None if p.grad is None else p.grad.detach().float()
        torch.nn.utils.clip_grad_norm_(masters,1.)
        opt.step()
        with torch.no_grad():
            for p,m in zip(params,masters):
                if m is not p:
                    p.copy_(m)
        tokens+=ids[:,:-1].numel()
        # Persist only coarse numerical history to keep large schedules small.
        if i==0 or (i+1)%max(1,min(50,steps//10))==0 or i+1==steps:
            elapsed=time.monotonic()-start
            row={"step":i+1,"loss":float(loss.detach()),"ce":float(ce.detach()),
                 "kl":float(kl.detach()),"hidden":float(hidden.detach()),"tokens":tokens,
                 "elapsed_seconds":elapsed,"eta_seconds":elapsed/(i+1)*(steps-i-1)}
            history.append(row)
            print(f"{label} {i+1}/{steps} loss={row['loss']:.4f} CE={row['ce']:.4f} KL={row['kl']:.4f} ETA={row['eta_seconds']:.0f}s",flush=True)
            if progress:
                progress(row)
    for m in col_layers:
        m.train_cols=m.c
    opt.zero_grad(set_to_none=True)
    student.zero_grad(set_to_none=True)
    student.eval()
    return {"steps":steps,"tokens":tokens,"trainable_parameters":sum(p.numel() for p in params),
            "history":history,"seconds":time.monotonic()-start}
