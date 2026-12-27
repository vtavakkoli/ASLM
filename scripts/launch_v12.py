#!/usr/bin/env python3
"""Reserve all requested idle ASLM GPU slots together for one FSDP2 run."""
import argparse
from contextlib import ExitStack
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time
from uuid import uuid4
from launch import inventory,busy,ROOT

# Import without requiring torch or NumPy in the lightweight launcher.
sys.path.insert(0,str(ROOT))
from aslm.v12_checkpoints import cleanup_incomplete


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpus",default="auto",help="physical GPU indices, intersected with existing CUDA visibility")
    p.add_argument("--world-size",type=int,default=8)
    p.add_argument("--wait-seconds",type=int,default=3600)
    p.add_argument("--gpu-memory-limit",type=float,default=512)
    p.add_argument("--rank-log-dir",help="persistent torchrun per-rank logs; default is OUTPUT.ranks (outside training output)")
    p.add_argument("--dry-run",action="store_true")
    p.add_argument("training_args",nargs=argparse.REMAINDER)
    a=p.parse_args()
    args=a.training_args[1:] if a.training_args[:1]==["--"] else a.training_args
    if a.world_size<1 or a.wait_seconds<1 or not args:p.error("provide positive GPU count and training arguments after --")
    if a.dry_run:
        print(f"Would reserve {a.world_size} GPUs, then run native training with {args}");return
    # Resolve the explicitly requested output directory before starting
    # workers; do not clean a directory that existed before this launch.
    output=None
    for i,arg in enumerate(args):
        if arg=="--output" and i+1<len(args):output=Path(args[i+1])
        elif arg.startswith("--output="):output=Path(arg.split("=",1)[1])
    if output is None:p.error("training arguments must include --output")
    if not output.is_absolute():output=ROOT/output
    rank_logs=Path(a.rank_log_dir) if a.rank_log_dir else output.with_name(output.name+".ranks")
    if not rank_logs.is_absolute():rank_logs=ROOT/rank_logs
    if rank_logs.resolve()==output.resolve() or output.resolve() in rank_logs.resolve().parents:
        p.error("--rank-log-dir must be outside the new training output directory")
    if output.exists() or output.is_symlink():p.error("training output already exists; choose a fresh run directory")
    visible=os.environ.get("CUDA_VISIBLE_DEVICES")
    permitted=set(visible.split(",")) if visible is not None else None
    requested=None if a.gpus=="auto" else set(a.gpus.split(","))
    allowed=[(i,u) for i,u,_,_ in inventory() if (permitted is None or str(i) in permitted or u in permitted)
             and (requested is None or str(i) in requested)]
    if len(allowed)<a.world_size:p.error(f"only {len(allowed)} requested/visible GPUs for {a.world_size} ranks")
    lock_dir=Path.home()/".cache"/"aslm-gpu-locks";lock_dir.mkdir(parents=True,exist_ok=True)
    until=time.monotonic()+a.wait_seconds
    while time.monotonic()<until:
        with ExitStack() as stack:
            chosen=[]
            for i,uuid in sorted(allowed,key=lambda x:x[1]):
                if len(chosen)==a.world_size:break
                lock=stack.enter_context((lock_dir/(uuid+".lock")).open("w"))
                try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:continue
                if busy(uuid,a.gpu_memory_limit):
                    fcntl.flock(lock,fcntl.LOCK_UN);continue
                chosen.append((i,uuid))
            if len(chosen)==a.world_size:
                chosen.sort()
                # Final prelaunch check; no processes on other GPUs are killed.
                if not any(busy(u,a.gpu_memory_limit) for _,u in chosen):
                    print(f"Reserved physical GPUs: {[i for i,_ in chosen]}",flush=True)
                    launch_id=uuid4().hex
                    env=dict(os.environ,CUDA_VISIBLE_DEVICES=",".join(u for _,u in chosen),PYTHONUNBUFFERED="1",
                             ASLM_TRAIN_LAUNCH_ID=launch_id)
                    rank_logs.mkdir(parents=True,exist_ok=False)
                    print(f"Per-rank logs: {rank_logs}",flush=True)
                    command=[sys.executable,"-m","torch.distributed.run","--standalone",
                             f"--nproc-per-node={a.world_size}","--log-dir",str(rank_logs),
                             "--tee","3","--module","aslm.v12_train",*args]
                    new_output=not output.exists() and not output.is_symlink()
                    rc=subprocess.call(command,cwd=ROOT,env=env)
                    print(f"Distributed worker exit code: {rc}; per-rank logs: {rank_logs}",flush=True)
                    if rc!=0 and new_output:
                        try:
                            marker=output/".aslm-launch-id"
                            if not marker.is_file() or marker.read_text()!=launch_id:return rc
                            removed,preserved=cleanup_incomplete(output)
                            for path in removed:print(f"Removed incomplete save: {path.name}",flush=True)
                            for path in preserved:print(f"Preserved potentially recoverable save: {path.name}",flush=True)
                        except OSError as exc:print(f"Checkpoint cleanup failed: {exc!r}; errno={exc.errno}",flush=True)
                    return rc
        print(f"Waiting for {a.world_size} idle GPU slots ({len(chosen)} available in last check)",flush=True)
        time.sleep(10)
    raise SystemExit("Required idle GPUs unavailable before timeout")


if __name__=="__main__":raise SystemExit(main())
