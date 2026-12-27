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
from launch import inventory,busy,ROOT


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpus",default="auto",help="physical GPU indices, intersected with existing CUDA visibility")
    p.add_argument("--world-size",type=int,default=8)
    p.add_argument("--wait-seconds",type=int,default=3600)
    p.add_argument("--gpu-memory-limit",type=float,default=512)
    p.add_argument("--dry-run",action="store_true")
    p.add_argument("training_args",nargs=argparse.REMAINDER)
    a=p.parse_args()
    args=a.training_args[1:] if a.training_args[:1]==["--"] else a.training_args
    if a.world_size<1 or a.wait_seconds<1 or not args:p.error("provide positive GPU count and training arguments after --")
    if a.dry_run:
        print(f"Would reserve {a.world_size} GPUs, then run native training with {args}");return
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
                    env=dict(os.environ,CUDA_VISIBLE_DEVICES=",".join(u for _,u in chosen),PYTHONUNBUFFERED="1")
                    command=[sys.executable,"-m","torch.distributed.run","--standalone",
                             f"--nproc-per-node={a.world_size}","--module","aslm.v12_train",*args]
                    return subprocess.call(command,cwd=ROOT,env=env)
        print(f"Waiting for {a.world_size} idle GPU slots ({len(chosen)} available in last check)",flush=True)
        time.sleep(10)
    raise SystemExit("Required idle GPUs unavailable before timeout")


if __name__=="__main__":raise SystemExit(main())
