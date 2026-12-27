"""Native ASLM training with single-device smoke and multi-GPU FSDP2."""
import argparse
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import shutil
import time
import traceback
import numpy as np
import torch
from torch.nn import functional as F
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import get_state_dict,set_state_dict
from torch.distributed.elastic.multiprocessing.errors import record
from .v11_delta import DeltaConfig,DeltaSpectralLM
from .v12_config import spec,counts
from .v12_data import sha256_file
from .smol_benchmark import write_report
from .v12_checkpoints import begin,commit,prune,complete


class TrainState:
    def __init__(self,model,optimizer):
        self.model=model;self.optimizer=optimizer
    def state_dict(self):
        model,optimizer=get_state_dict(self.model,self.optimizer)
        return {"model":model,"optimizer":optimizer}
    def load_state_dict(self,state):
        set_state_dict(self.model,self.optimizer,model_state_dict=state["model"],optim_state_dict=state["optimizer"])


def setup(device,threads):
    torch.set_num_threads(threads)
    torch.set_float32_matmul_precision("highest")
    world=int(os.environ.get("WORLD_SIZE","1"));rank=int(os.environ.get("RANK","0"))
    local=int(os.environ.get("LOCAL_RANK","0"))
    if world>1:
        if device!="cuda" or torch.cuda.device_count()<world:raise RuntimeError("single-node FSDP2 requires one visible CUDA device per rank")
        torch.cuda.set_device(local)
        dist.init_process_group("nccl",device_id=torch.device(f"cuda:{local}"))
    elif device=="cuda":torch.cuda.set_device(0)
    return rank,world,torch.device(f"cuda:{local}" if device=="cuda" else "cpu")


def barrier(world):
    if world>1:dist.barrier(device_ids=[torch.cuda.current_device()])


@record
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--preset",choices=("tiny","2b"),default="2b")
    p.add_argument("--data",required=True);p.add_argument("--output",required=True)
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    p.add_argument("--precision",choices=("float32","bfloat16"),default="bfloat16")
    p.add_argument("--tokens",type=int,required=True)
    p.add_argument("--micro-batch",type=int,default=1);p.add_argument("--accumulation",type=int,default=4)
    p.add_argument("--lr",type=float,default=2e-4);p.add_argument("--warmup-steps",type=int,default=50)
    p.add_argument("--save-every",type=int,default=100);p.add_argument("--log-every",type=int,default=10)
    p.add_argument("--seed",type=int,default=42);p.add_argument("--threads",type=int,default=4)
    p.add_argument("--resume",help="completed distributed checkpoint directory")
    p.add_argument("--save-on-resume",action="store_true",help="save a full checkpoint at the resumed cursor before training, to validate the destination storage")
    p.add_argument("--keep-checkpoints",type=int,default=1,help="keep newest N complete checkpoints in this run (0=keep all)")
    p.add_argument("--prune-resume-checkpoint",action="store_true",help="include the explicitly resumed checkpoint in retention, only after a newer checkpoint commits")
    p.add_argument("--no-activation-checkpointing",action="store_true")
    a=p.parse_args()
    if min(a.tokens,a.micro_batch,a.accumulation,a.save_every,a.log_every,a.threads)<1 or a.lr<=0 or a.warmup_steps<0 or a.keep_checkpoints<0:
        p.error("invalid settings")
    if a.prune_resume_checkpoint and (not a.resume or a.keep_checkpoints==0):
        p.error("--prune-resume-checkpoint requires --resume and positive retention")
    if a.save_on_resume and not a.resume:p.error("--save-on-resume requires --resume")
    rank,world,device=setup(a.device,a.threads)
    try:run(a,rank,world,device)
    except BaseException:
        # DCP CheckpointException may derive from BaseException rather than
        # Exception. Always display the rank traceback before teardown.
        print(f"Native training failed on rank {rank}",flush=True)
        traceback.print_exc()
        raise
    finally:
        if world>1:dist.destroy_process_group()


def run(a,rank,world,device):
    data_dir=Path(a.data);meta=json.loads((data_dir/"metadata.json").read_text())
    context=meta["context"];batch=a.micro_batch
    per_step=world*batch*context*a.accumulation
    if a.tokens%per_step or a.tokens>meta["available_training_tokens"]:
        raise ValueError(f"--tokens must be a multiple of {per_step} and fit prepared data")
    if a.preset=="2b" and (device.type!="cuda" or world<4):
        raise ValueError("2B training requires at least four CUDA ranks (eight recommended)")
    if a.precision=="bfloat16" and device.type=="cuda" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA BF16 not supported")
    root=Path(a.output)
    if rank==0:
        root.mkdir(parents=True,exist_ok=False)
        if os.environ.get("ASLM_TRAIN_LAUNCH_ID"):
            (root/".aslm-launch-id").write_text(os.environ["ASLM_TRAIN_LAUNCH_ID"])
        if sha256_file(data_dir/"train.npy")!=meta["train_data_sha256"] or sha256_file(data_dir/"tokenizer"/"tokenizer.json")!=meta["tokenizer_sha256"]:
            raise RuntimeError("prepared data or tokenizer checksum mismatch")
    barrier(world)
    data=np.load(data_dir/"train.npy",mmap_mode="r")
    if data.shape!=(meta["rows"],context+1) or data.dtype!=np.int32:raise ValueError("invalid prepared training windows")
    c=spec(a.preset,meta["vocab_size"]);expected=counts(c)
    settings={"preset":a.preset,"world_size":world,"context":context,"micro_batch":batch,"accumulation":a.accumulation,
              "precision":a.precision,"seed":a.seed,"lr":a.lr,"warmup_steps":a.warmup_steps,
              "activation_checkpointing":not a.no_activation_checkpointing,
              "train_data_sha256":meta["train_data_sha256"],"tokenizer_sha256":meta["tokenizer_sha256"]}
    torch.manual_seed(a.seed)
    model=DeltaSpectralLM(DeltaConfig(**asdict(c))) # FP32 CPU initialization; no dense weight bank.
    actual=sum(p.numel() for p in model.parameters())
    if actual!=expected["trainable_parameters"]:raise RuntimeError(f"parameter count mismatch: {actual} vs {expected}")
    model.activation_checkpointing=settings["activation_checkpointing"]
    if world>1:
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.fsdp import fully_shard,MixedPrecisionPolicy
        mesh=init_device_mesh("cuda",(world,))
        policy=MixedPrecisionPolicy(param_dtype=torch.bfloat16 if a.precision=="bfloat16" else None,
                                    reduce_dtype=torch.float32)
        # One block per sharding group; tied embeddings stay in root group.
        for block in model.blocks:fully_shard(block,mesh=mesh,mp_policy=policy)
        fully_shard(model,mesh=mesh,mp_policy=policy)
    else:model.to(device)
    model.train()
    optimizer=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=.01,foreach=False)
    state=TrainState(model,optimizer)
    step=0;total_steps=a.tokens//per_step
    if a.resume:
        checkpoint=Path(a.resume);old=complete(checkpoint)
        if old is None or old.get("settings")!=settings:
            raise ValueError("resume requires a completed checkpoint and identical tokenizer/data/model/training settings")
        step=old["steps"]
        if not 0<=step<total_steps:raise ValueError("resume token cursor is not before new target")
        dcp.load({"training":state},checkpoint_id=str(checkpoint/"shards"))
    report={"version":"0.12.2","status":"training","architecture":"delta-spectral-hybrid",
            "model":"aslm-2b" if a.preset=="2b" else "aslm-tiny","variant":"delta-spectral",
            "delta_config":asdict(model.config),"parameter_counts":expected,
            "settings":settings,"protocol":{"tokens":a.tokens,"milestones":[a.tokens],"context":context,"batch":batch*world*a.accumulation,
                "seed":a.seed,"data_seed":meta["data_seed"],"precision":a.precision,"corpus":meta["corpus"],
                "lr":a.lr,"tiny":a.preset=="tiny","k":c.k,"rank":c.delta_rank,"attention_every":c.attention_every,"chunk":c.chunk},
            "train_data_sha256":meta["train_data_sha256"],"history":[],
            "checkpoint_retention":{"keep":a.keep_checkpoints,"include_resume":a.prune_resume_checkpoint,"save_on_resume":a.save_on_resume,"events":[]}}
    if rank==0:
        print(f"Native {a.preset}: {actual:,} trainable parameters; {world} ranks; {per_step:,} tokens/step",flush=True)
        print(f"Checkpoint retention: {a.keep_checkpoints or 'all'}; "
              f"estimated FP32 Adam checkpoint {actual*12/1e9:.2f} GB",flush=True)
        write_report(root/"training.json",report)
    def save_checkpoint(at_step):
        cursor=at_step*per_step
        folder=root/f"checkpoint-{cursor}.incomplete"
        save_start=time.monotonic()
        if rank==0:
            begin(root,cursor)
            print(f"Saving checkpoint at {cursor:,} tokens (staging)",flush=True)
        barrier(world)
        dcp.save({"training":state},checkpoint_id=str(folder/"shards"))
        barrier(world)
        if rank==0:
            shutil.copytree(data_dir/"tokenizer",folder/"tokenizer")
            write_report(folder/"metadata.json",{**report,"status":"checkpoint","actual_tokens":cursor,"steps":at_step})
            final=commit(folder)
            print(f"Checkpoint: {final.name} ({time.monotonic()-save_start:.1f}s)",flush=True)
            # The replacement is committed before old tensor shards are
            # retired. Preserve metadata and training reports.
            removed=prune(root,final,a.keep_checkpoints,a.resume if a.prune_resume_checkpoint else None)
            report["checkpoint_retention"]["events"].append({
                "committed_tokens":cursor,"save_seconds":time.monotonic()-save_start,"retired_checkpoints":[p.name for p in removed]})
            for p in removed:print(f"Retired checkpoint weights: {p.name}",flush=True)
            write_report(root/"training.json",report)
        barrier(world)
    if a.save_on_resume:
        if rank==0:print("Validating destination with a full checkpoint before further training",flush=True)
        save_checkpoint(step)
    start=time.monotonic();start_step=step
    while step<total_steps:
        optimizer.zero_grad(set_to_none=True)
        optimizer.param_groups[0]["lr"]=a.lr*min(1.0,(step+1)/max(a.warmup_steps,1))
        total_loss=torch.zeros((),device=device,dtype=torch.float32)
        for micro in range(a.accumulation):
            # Each rank sees disjoint contiguous windows. No repeated sample
            # and no padded token counts; optimizer steps use exact budgets.
            first=((step*a.accumulation+micro)*world+rank)*batch
            ids=torch.from_numpy(np.array(data[first:first+batch],copy=True)).to(device=device,dtype=torch.long)
            with torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=world==1 and a.precision=="bfloat16"):
                logits=model(input_ids=ids[:,:-1],use_cache=False).logits
                loss=F.cross_entropy(logits.reshape(-1,logits.shape[-1]).float(),ids[:,1:].reshape(-1))
            (loss/a.accumulation).backward()
            total_loss+=loss.detach()/a.accumulation
        if world>1:dist.all_reduce(total_loss);total_loss/=world
        if not bool(torch.isfinite(total_loss)):raise FloatingPointError("nonfinite training loss")
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        optimizer.step();step+=1
        if step==start_step+1 or step%a.log_every==0 or step==total_steps or step%a.save_every==0:
            elapsed=time.monotonic()-start
            tps=(step-start_step)*per_step/max(elapsed,1e-9)
            peak=torch.tensor(torch.cuda.max_memory_allocated(device) if device.type=="cuda" else 0,device=device,dtype=torch.int64)
            if world>1:dist.all_reduce(peak,op=dist.ReduceOp.MAX)
            row={"steps":step,"tokens":step*per_step,"loss":float(total_loss),"seconds":elapsed,
                 "train_tokens_per_second":tps,"eta_seconds":(total_steps-step)*per_step/max(tps,1e-9),
                 "max_rank_peak_cuda_bytes":int(peak)}
            report["history"].append(row);report["latest"]=row
            if rank==0:
                print(f"Train {row['tokens']:,}/{a.tokens:,} | step {step}/{total_steps} | loss {row['loss']:.4f} | {tps:.1f} tok/s | ETA {row['eta_seconds']:.0f}s",flush=True)
                write_report(root/"training.json",report)
        if step%a.save_every==0 or step==total_steps:save_checkpoint(step)
    if rank==0:
        report["status"]="completed";write_report(root/"training.json",report)


if __name__=="__main__":main()
