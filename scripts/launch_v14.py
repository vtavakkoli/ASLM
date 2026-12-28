#!/usr/bin/env python3
"""Reserve one idle GPU and run smoke -> gated V14 campaign in the same process."""
import argparse
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from launch import inventory,busy

ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpus",default="auto");p.add_argument("--output-dir")
    p.add_argument("--wait-seconds",type=int,default=3600)
    p.add_argument("--gpu-memory-limit",type=float,default=512)
    a,extra=p.parse_known_args()
    if extra and extra[0]=="--":extra=extra[1:]
    if "--output" in extra or "--device" in extra: p.error("launcher owns --device and --output")
    run=Path(a.output_dir or f"logs/aslm-v14-{datetime.now():%Y%m%d-%H%M%S}").resolve()
    run.mkdir(parents=True,exist_ok=False)
    latest=ROOT/"logs"/"v14-latest.txt"
    latest.parent.mkdir(exist_ok=True)
    latest.write_text(str(run)+"\n")
    print("Results:",run,flush=True)
    lock_dir=Path.home()/".cache"/"aslm-gpu-locks";lock_dir.mkdir(parents=True,exist_ok=True)
    visible=os.environ.get("CUDA_VISIBLE_DEVICES")
    permitted=set(visible.split(",")) if visible is not None else None
    requested=None if a.gpus=="auto" else set(a.gpus.split(","))
    allowed=[(i,u) for i,u,_,_ in inventory() if
        (permitted is None or str(i) in permitted or u in permitted) and
        (requested is None or str(i) in requested or u in requested)]
    if not allowed:raise SystemExit("No requested GPUs within CUDA_VISIBLE_DEVICES")
    deadline=time.monotonic()+a.wait_seconds
    while True:
        for i,u in allowed:
            with (lock_dir/(u+".lock")).open("a") as lock:
                try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:continue
                try:
                    if busy(u,a.gpu_memory_limit):continue
                    print(f"Reserved physical GPU {i}; smoke must pass before training",flush=True)
                    env=dict(os.environ,CUDA_VISIBLE_DEVICES=u,PYTHONUNBUFFERED="1",TOKENIZERS_PARALLELISM="false")
                    return subprocess.call([sys.executable,"-u","-m","aslm.v14_campaign",
                        "--device","cuda:0","--output",str(run),*extra],cwd=ROOT,env=env)
                finally:fcntl.flock(lock,fcntl.LOCK_UN)
        if time.monotonic()>=deadline:
            (run/"status.json").write_text(json.dumps({"status":"blocked","reason":"no idle GPU"}))
            return 1
        print("Waiting for one idle permitted GPU",flush=True);time.sleep(15)

if __name__=="__main__":raise SystemExit(main())
