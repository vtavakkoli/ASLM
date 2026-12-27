"""One learned request-level controller, not an expensive per-layer bound."""
import torch
from torch.nn import functional as F
from .v10 import set_tier10


@torch.inference_mode()
def feature(model,prompt):
    # Fixed-dimensional cheap summary of only the context (no answer tokens).
    e=model.get_input_embeddings()(prompt[:,:32]).float()
    norms=e.square().mean(-1).sqrt()
    n=torch.tensor([prompt.shape[1]/256],device=e.device)
    return torch.stack((e.abs().mean(),e.square().mean().sqrt(),e.mean(),
                        norms.mean(),norms.std(unbiased=False),n[0]))


@torch.inference_mode()
def label_on_window(model,ids,delta):
    p=max(1,ids.shape[1]//2)
    x=feature(model,ids[:,:p])
    losses=[]
    for f in (1.,.5):
        set_tier10(model,f)
        log=model(input_ids=ids[:,:-1],use_cache=False).logits[:,p-1:].float()
        y=ids[:,p:]
        losses.append(F.cross_entropy(log.reshape(-1,log.shape[-1]),y.flatten()).item())
    return x.cpu(),float(losses[1]<=losses[0]+delta)


def fit_controller(model,windows,device,delta=.1,threshold=.8):
    if len(windows)<8 or not 0<threshold<1 or delta<0:
        raise ValueError("controller requires >=8 separate validation windows")
    xs=[];ys=[]
    for i,w in enumerate(windows):
        x,y=label_on_window(model,w[None].to(device,dtype=torch.long),delta)
        xs.append(x);ys.append(y)
        if (i+1)%16==0 or i+1==len(windows):
            print(f"Controller calibration {i+1}/{len(windows)}",flush=True)
    set_tier10(model,1.)
    # Contiguous validation split: fit classifier, then check false-low rate
    # without using the final held-out test fold.
    X=torch.stack(xs).float();Y=torch.tensor(ys)
    cut=max(4,int(.75*len(X)))
    mean=X[:cut].mean(0);std=X[:cut].std(0,unbiased=False).clamp_min(1e-6)
    train=(X[:cut]-mean)/std
    w=torch.zeros(6,requires_grad=True);b=torch.zeros((),requires_grad=True)
    opt=torch.optim.Adam([w,b],lr=.04)
    for _ in range(150):
        loss=F.binary_cross_entropy_with_logits(train@w+b,Y[:cut])+.01*w.square().sum()
        opt.zero_grad();loss.backward();opt.step()
    prob=((((X[cut:]-mean)/std)@w.detach())+b.detach()).sigmoid()
    low=prob>=threshold
    bad=(low&(Y[cut:]==0)).sum().item()
    selected=low.sum().item()
    # Conservative fallback if the low tier fails any calibration holdout
    # example. This is not a statistical guarantee on future contexts.
    enabled=selected>0 and bad==0
    return {"mean":mean.tolist(),"std":std.tolist(),"weight":w.detach().tolist(),
            "bias":float(b.detach()),"threshold":threshold,"delta_nll":delta,
            "enabled":enabled,"fit_windows":cut,"validation_windows":len(X)-cut,
            "fit_low_eligible":float(Y[:cut].mean()),"validation_low_selected":int(selected),
            "validation_false_low":int(bad)}


class Controller:
    def __init__(self,state,device):
        self.state=state
        self.mean=torch.tensor(state["mean"],device=device)
        self.std=torch.tensor(state["std"],device=device)
        self.w=torch.tensor(state["weight"],device=device)
    @torch.inference_mode()
    def choose(self,model,prompt):
        if not self.state["enabled"]:
            return 1.
        prob=(((feature(model,prompt)-self.mean)/self.std)@self.w+self.state["bias"]).sigmoid()
        return .5 if float(prob)>=self.state["threshold"] else 1.
