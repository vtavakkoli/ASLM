"""Memory-aware AdamW for native spectral students, without shrinking the model.

FP32 parameters and gradients are retained in every mode; gradients may reside on CPU. AdamW8bit uses
bitsandbytes blockwise optimizer states; CPU offload uses exact FP32 moments
and a bounded transfer buffer. Only single-device training uses these paths.
"""
import math
import torch


GIB = 2**30
CHOICES = ("auto", "adamw", "adamw8bit", "cpu-offload", "cpu-grad-offload")


def resolve(requested, gpu_gib, world=1, cuda=True, bnb_available=True):
    if requested not in CHOICES:
        raise ValueError(f"unknown optimizer {requested}")
    if not cuda or world>1:
        if requested not in ("auto","adamw"):
            raise ValueError("8-bit/offloaded optimizer requires single-device CUDA")
        return "adamw"
    if requested!="auto":
        return requested
    if gpu_gib>=38:
        return "adamw"
    if gpu_gib<18:
        return "cpu-grad-offload"
    return "adamw8bit" if bnb_available else "cpu-offload"


def estimate(parameters, mode):
    # Approximate large-tensor bytes; alignment, quantization scales, small
    # FP32 states, activations, autocast and allocator reserve are additional.
    gpu_bytes_per_parameter={"adamw":16,"adamw8bit":10,"cpu-offload":8,"cpu-grad-offload":4}[mode]
    return {"gpu_parameter_gradient_optimizer_bytes_estimate":parameters*gpu_bytes_per_parameter,
            "cpu_optimizer_moment_bytes_estimate":parameters*8 if mode in ("cpu-offload","cpu-grad-offload") else 0,
            "cpu_gradient_bytes_estimate":parameters*4 if mode=="cpu-grad-offload" else 0,
            "note":"training arrays only; excludes activations, temporary buffers and allocator reserve"}


class CPUOffloadedAdamW(torch.optim.Optimizer):
    """Single-device FP32 AdamW with moments on CPU and chunked transfers.

    Maintains FP32 weights on GPU; CPU moments are never moved wholesale to
    CUDA. No optimizer state is kept in the portable model checkpoints.
    """
    def __init__(self,params,lr=1e-3,betas=(.9,.999),eps=1e-8,weight_decay=.01,
                 chunk_elements=2**20,gradient_offload=False):
        if lr<0 or eps<0 or weight_decay<0 or not all(0<=b<1 for b in betas) or chunk_elements<1:
            raise ValueError("invalid CPU AdamW configuration")
        super().__init__(params,dict(lr=lr,betas=betas,eps=eps,weight_decay=weight_decay))
        self.chunk_elements=chunk_elements
        self.gradient_offload=gradient_offload
        self.cpu_grads={}
        self._grad_hooks=[]
        if gradient_offload:
            for group in self.param_groups:
                for p in group["params"]:
                    if p.requires_grad:
                        self._grad_hooks.append(p.register_post_accumulate_grad_hook(self._offload_grad))

    @torch.no_grad()
    def _offload_grad(self,p):
        if p.grad is None:return
        g=p.grad.detach().to(device="cpu",dtype=torch.float32,copy=True)
        if p in self.cpu_grads:self.cpu_grads[p].add_(g)
        else:self.cpu_grads[p]=g
        p.grad=None

    def zero_grad(self,set_to_none=True):
        super().zero_grad(set_to_none=set_to_none)
        self.cpu_grads.clear()

    @torch.no_grad()
    def unscale_and_clip(self,loss_scale,max_norm=1.):
        if not self.gradient_offload:raise RuntimeError("CPU gradient offload is disabled")
        if not self.cpu_grads:raise RuntimeError("no offloaded gradients")
        norms=torch.stack([torch.linalg.vector_norm(g) for g in self.cpu_grads.values()])
        scaled_norm=float(torch.linalg.vector_norm(norms))
        norm=scaled_norm/loss_scale
        if math.isfinite(norm):
            factor=min(1.,max_norm/(norm+1e-6))/loss_scale
            for g in self.cpu_grads.values():g.mul_(factor)
        return norm

    @torch.no_grad()
    def step(self,closure=None):
        loss=None
        if closure is not None:
            with torch.enable_grad():loss=closure()
        for group in self.param_groups:
            lr,beta1,beta2=group["lr"],*group["betas"]
            for p in group["params"]:
                g=self.cpu_grads.get(p) if self.gradient_offload else p.grad
                if g is None:continue
                if p.dtype!=torch.float32 or not p.is_contiguous() or g.is_sparse:
                    raise ValueError("CPU-offload AdamW requires contiguous FP32 parameters and dense gradients")
                flat=p.detach().view(-1);grad=g.detach().reshape(-1)
                state=self.state[p]
                if not state:
                    state["step"]=0
                    state["exp_avg"]=torch.zeros(p.numel(),dtype=torch.float32,device="cpu")
                    state["exp_avg_sq"]=torch.zeros_like(state["exp_avg"])
                state["step"]+=1;step=state["step"]
                correction1=1-beta1**step
                correction2=math.sqrt(1-beta2**step)
                for start in range(0,p.numel(),self.chunk_elements):
                    end=min(start+self.chunk_elements,p.numel())
                    w=flat[start:end].to(device="cpu",dtype=torch.float32,copy=True)
                    g=grad[start:end].to(device="cpu",dtype=torch.float32)
                    m=state["exp_avg"][start:end];v=state["exp_avg_sq"][start:end]
                    m.mul_(beta1).add_(g,alpha=1-beta1)
                    v.mul_(beta2).addcmul_(g,g,value=1-beta2)
                    w.mul_(1-lr*group["weight_decay"])
                    denom=v.sqrt().div_(correction2).add_(group["eps"])
                    w.addcdiv_(m,denom,value=-lr/correction1)
                    flat[start:end].copy_(w)
        return loss


def make_optimizer(params,requested,lr,device,world,parameters):
    cuda=device.type=="cuda"
    gib=torch.cuda.get_device_properties(device).total_memory/GIB if cuda else 0.
    bnb=None;unavailable=None
    if cuda and world==1 and (requested=="adamw8bit" or requested=="auto" and 18<=gib<38):
        try:
            from bitsandbytes import optim as bnb
        except Exception as exc:
            unavailable=repr(exc)
    mode=resolve(requested,gib,world,cuda,bnb is not None)
    if mode=="adamw8bit":
        if bnb is None:raise RuntimeError("bitsandbytes AdamW8bit unavailable: "+str(unavailable))
        opt=bnb.AdamW8bit(params,lr=lr,weight_decay=.01,min_8bit_size=4096,block_wise=True)
    elif mode in ("cpu-offload","cpu-grad-offload"):
        opt=CPUOffloadedAdamW(params,lr=lr,weight_decay=.01,gradient_offload=mode=="cpu-grad-offload")
    else:
        opt=torch.optim.AdamW(params,lr=lr,weight_decay=.01,foreach=False,fused=(cuda and world==1))
    info={"requested":requested,"resolved":mode,"gpu_capacity_gib":gib,
          "parameter_dtype":"float32","gradient_dtype":"float32",
          "autocast_weight_cache":mode=="adamw",
          **estimate(parameters,mode)}
    if unavailable and requested=="auto":info["fallback_reason"]=unavailable
    if world>1:info["note"]+="; global model estimate before sharding"
    return opt,info


def memory_snapshot(device):
    if device.type!="cuda":return {}
    free,total=torch.cuda.mem_get_info(device)
    return {"free_bytes":int(free),"total_bytes":int(total),
            "allocated_bytes":int(torch.cuda.memory_allocated(device)),
            "reserved_bytes":int(torch.cuda.memory_reserved(device)),
            "peak_allocated_bytes":int(torch.cuda.max_memory_allocated(device)),
            "peak_reserved_bytes":int(torch.cuda.max_memory_reserved(device))}
