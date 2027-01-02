"""Teacher-aligned, block-DCT initialization; never reconstruct dense student weights.

The hidden subspace is common to all 32 teacher layers. FFN neurons are selected
per layer by outgoing weight energy. The nonlinear student is not claimed to
be equivalent to the teacher after the basis change; KD is still necessary.
"""
import torch
from .v08 import basis_for
from .v14_ops import backbone
from .v16_campaign import atomic_save


@torch.no_grad()
def initialize(teacher,c,out,seed,compute_device=None):
    w=teacher.get_input_embeddings().weight
    if w.shape[1]<c.dim:
        raise ValueError("teacher hidden width too small for aligned initialization")
    device=compute_device or w.device; d=basis_for(8,device)
    rng=torch.Generator().manual_seed(seed)
    ids=torch.randperm(w.shape[0],generator=rng)[:min(4096,w.shape[0])].to(w.device)
    sample=w.index_select(0,ids).to(device=device,dtype=torch.float32)
    hidden=sample.square().mean(0).topk(c.dim).indices.sort().values
    sample=sample.index_select(1,hidden)
    torch.manual_seed(seed)
    _,_,directions=torch.pca_lowrank(sample,q=c.embedding_rank,center=False,niter=2)
    coords=torch.cat([(w[i:i+4096].index_select(1,hidden.to(w.device)).to(device=device,dtype=torch.float32)@directions).cpu()
                       for i in range(0,w.shape[0],4096)])
    lift=(d@directions.reshape(c.dim//8,8,c.embedding_rank)).reshape(c.dim,c.embedding_rank)
    atomic_save({"embedding":coords.bfloat16(),"lift":lift.cpu().bfloat16()},out/"embedding-init.pt")
    folder=out/"layer-init";folder.mkdir(exist_ok=True)
    def compact(weight,rows,cols):
        m,n=len(rows),len(cols)
        # Selected teacher submatrix, transformed in orthonormal 8x8 tiles.
        a=weight.index_select(0,rows.to(weight.device)).index_select(1,cols.to(weight.device)).to(device=device,dtype=torch.float32)
        s=d@a.reshape(m//8,8,n//8,8).permute(0,2,1,3)@d.T
        score=s.square().sum((0,2))
        idx=score.topk(c.k//8,dim=-1).indices.sort(-1).values
        v=s.gather(-1,idx[None,:,None,:].expand(m//8,n//8,8,c.k//8))
        bank=v.permute(0,2,1,3).reshape(m,n*c.k//64).contiguous()
        return {"weight":bank.cpu().bfloat16(),"support":idx.cpu(),"scores":score.cpu()}
    for i,layer in enumerate(backbone(teacher).layers):
        mlp=layer.mlp
        # Deterministic activation-agnostic outgoing energy proxy (not activation calibration).
        down=mlp.down_proj.weight
        if down.shape[1]<c.ff:
            raise ValueError(f"teacher FFN layer {i+1} is smaller than student")
        neuron=down[::8].to(device=device,dtype=torch.float32).square().sum(0).topk(c.ff).indices.sort().values
        state={"gate_proj":compact(mlp.gate_proj.weight,neuron,hidden),
               "up_proj":compact(mlp.up_proj.weight,neuron,hidden),
               "down_proj":compact(down,hidden,neuron)}
        atomic_save(state,folder/f"{i:02d}.pt")
        print(f"Teacher-aligned spectral FFN {i+1}/{c.layers}",flush=True)
    return {"embedding":"sampled PCA aligned to native DCT lift","ffn_layers":c.layers,
            "mixer_initialization":"native random (different teacher/student geometry)",
            "selection":"teacher embedding and FFN outgoing weight energy, block DCT top-K"}


@torch.no_grad()
def restore(model,source):
    init=torch.load(source/"embedding-init.pt",weights_only=True,map_location="cpu")
    model.embed.weight.copy_(init["embedding"]);model.lift.weight.copy_(init["lift"])
    for i,b in enumerate(model.blocks):
        state=torch.load(source/"layer-init"/f"{i:02d}.pt",weights_only=True,map_location="cpu")
        for name,row in state.items():
            p=getattr(b.mlp,name);idx=row["support"]
            p.weight.copy_(row["weight"]);p.scores.copy_(row["scores"])
            p.fixed_support.copy_(idx)
            p.fixed_flat.copy_((idx+torch.arange(p.ni)[:,None]*8).flatten())
            p.selected_basis.copy_(p.basis[idx].transpose(-1,-2))
