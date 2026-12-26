#!/usr/bin/env python3
"""Schedule independent V0.8 ablations on idle allocated GPUs."""
import argparse
import concurrent.futures
import fcntl
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time
from datetime import datetime
from launch import inventory,busy,ROOT


PROFILES={
    "mag56":["--k","56","--selection","magnitude","--steps","0"],
    "mag60":["--k","60","--selection","magnitude","--steps","0"],
    "act56":["--k","56","--selection","activation","--steps","0"],
    "adaptive56":["--k","56","--adaptive","--steps","0"],
    "distill56":["--k","56"],
    "distill-adaptive56":["--k","56","--adaptive"],
    "persistent64-control":["--k","64","--scope","all","--persistent","--no-quantize","--selection","magnitude","--steps","0"],
    "persistent56":["--k","56","--scope","all","--adaptive","--persistent"],
    "act56-gemm":["--k","56","--steps","0","--backend","gemm"],
    "dense-bf16":["--reference-only","--dtype","bfloat16"],
    "dense-int8":["--reference-only","--dense-int8"],
}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpus",default="auto")
    p.add_argument("--profiles",nargs="+",choices=list(PROFILES),default=list(PROFILES))
    p.add_argument("--limit",type=int,default=50)
    p.add_argument("--suite",choices=("fast50","all"),default="all")
    p.add_argument("--steps",type=int,default=50)
    p.add_argument("--calibration",type=int,default=16)
    p.add_argument("--context",type=int,default=128)
    p.add_argument("--windows",type=int,default=50)
    p.add_argument("--prompts",type=int,default=5)
    p.add_argument("--tokens",type=int,default=64)
    p.add_argument("--repeats",type=int,default=2)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--eval-fold",type=int,default=0)
    p.add_argument("--dtype",choices=("float32","bfloat16"),default="float32")
    p.add_argument("--wait-seconds",type=int,default=900)
    p.add_argument("--gpu-memory-limit",type=float,default=512)
    p.add_argument("--save-models",action="store_true")
    p.add_argument("--output-dir")
    a=p.parse_args()
    if len(set(a.profiles))!=len(a.profiles):
        p.error("profiles must be unique")
    if min(a.limit,a.context,a.windows,a.prompts,a.tokens,a.repeats,a.calibration,a.wait_seconds)<1 or a.steps<0 or a.limit>50 or a.prompts>a.windows:
        p.error("invalid experiment settings")
    visible=os.environ.get("CUDA_VISIBLE_DEVICES")
    permitted=set(visible.split(",")) if visible is not None else None
    requested=None if a.gpus=="auto" else set(a.gpus.split(","))
    allowed=[(i,u) for i,u,_,_ in inventory()
             if (permitted is None or str(i) in permitted or u in permitted)
             and (requested is None or str(i) in requested)]
    if not allowed:
        raise SystemExit("No requested GPU within CUDA visibility")
    run=Path(a.output_dir or f"logs/aslm-v08-{datetime.now():%Y%m%d-%H%M%S}").resolve()
    run.mkdir(parents=True,exist_ok=False)
    tasks=queue.Queue()
    for profile in a.profiles:
        tasks.put(profile)
    status={x:{"status":"queued"} for x in a.profiles}
    lock=threading.Lock();started=time.monotonic()

    def update(profile=None,**values):
        with lock:
            if profile:
                status[profile].update(values)
                print(profile,status[profile],flush=True)
            data={"total":len(status),"finished":sum(x["status"] in ("passed","failed") for x in status.values()),
                  "elapsed_seconds":time.monotonic()-started,"jobs":status}
            temp=run/"status.tmp";temp.write_text(json.dumps(data,indent=2));temp.replace(run/"status.json")
    update()
    print("Available GPU slots:",len(allowed),flush=True)

    def worker(card):
        index,uuid=card
        locks=Path.home()/".cache"/"aslm-gpu-locks";locks.mkdir(parents=True,exist_ok=True)
        deadline=time.monotonic()+a.wait_seconds
        with (locks/(uuid+".lock")).open("w") as f:
            while not tasks.empty() and time.monotonic()<deadline:
                try:
                    fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:
                    time.sleep(5);continue
                try:
                    if busy(uuid,a.gpu_memory_limit):
                        time.sleep(5);continue
                    try:
                        name=tasks.get_nowait()
                    except queue.Empty:
                        break
                    update(name,status="running");print(f"START {name} on allocated slot {index}",flush=True)
                    cmd=[sys.executable,"-u","-m","aslm.v08_benchmark","--device","cuda:0",
                         "--dtype",a.dtype,"--limit",str(a.limit),"--suite",a.suite,
                         "--steps",str(a.steps),"--calibration",str(a.calibration),"--context",str(a.context),
                         "--windows",str(a.windows),"--prompts",str(a.prompts),"--tokens",str(a.tokens),
                         "--repeats",str(a.repeats),"--seed",str(a.seed),"--eval-fold",str(a.eval_fold),
                         "--output",str(run/(name+".json"))]+PROFILES[name]
                    if a.save_models and not name.startswith("dense-") and name!="persistent64-control":
                        cmd+=["--save-model",str(run/(name+"-model"))]
                    try:
                        with (run/(name+".log")).open("w") as log:
                            rc=subprocess.run(cmd,cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=uuid,
                                              PYTHONUNBUFFERED="1"),stdout=log,stderr=subprocess.STDOUT).returncode
                        update(name,status="passed" if rc==0 else "failed",exit_code=rc)
                    except Exception:
                        update(name,status="failed")
                    finally:
                        tasks.task_done()
                    deadline=time.monotonic()+a.wait_seconds
                finally:
                    fcntl.flock(f,fcntl.LOCK_UN)
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(allowed)) as pool:
        list(pool.map(worker,allowed))
    for name in status:
        if status[name]["status"]=="queued":
            update(name,status="failed",reason="no idle GPU before timeout")
    print("Results:",run,flush=True)
    if any(v["status"]!="passed" for v in status.values()):
        raise SystemExit(1)


if __name__=="__main__":
    main()
