#!/usr/bin/env python3
"""Schedule paired SmolLM2 FastEval-50 profiles on idle, allocated GPUs."""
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
from launch import inventory, busy, ROOT

# Full rank FP32 reference then several loss/compute trade-offs.
PROFILES = {
    "full64": ["--scope","all","--k","64","--backend","gemm","--no-quantize"],
    "mlp48": ["--scope","mlp","--k","48","--backend","auto"],
    "mlp32": ["--scope","mlp","--k","32","--backend","auto"],
    "all48": ["--scope","all","--k","48","--backend","auto"],
    "all32": ["--scope","all","--k","32","--backend","auto"],
    "all16": ["--scope","all","--k","16","--backend","auto"],
    "mlp32-gemm": ["--scope","mlp","--k","32","--backend","gemm"],
    "mlp32-hybrid": ["--scope","mlp","--k","32","--backend","auto","--prefill-gemm"],
}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpus",default="auto")
    p.add_argument("--profiles",nargs="+",choices=tuple(PROFILES),default=list(PROFILES))
    p.add_argument("--limit",type=int,default=50)
    p.add_argument("--tokens",type=int,default=24)
    p.add_argument("--dtype",choices=("float32","bfloat16"),default="float32")
    p.add_argument("--repeats",type=int,default=1)
    p.add_argument("--wait-seconds",type=int,default=900)
    p.add_argument("--gpu-memory-limit",type=float,default=512)
    p.add_argument("--output-dir")
    p.add_argument("--save-models",action="store_true",help="save custom packed checkpoints, except full64")
    a=p.parse_args()
    if not 1<=a.limit<=50 or min(a.tokens,a.repeats,a.wait_seconds)<1:
        p.error("invalid evaluation limits")
    if len(set(a.profiles))!=len(a.profiles):
        p.error("profiles must be unique")
    visible=os.environ.get("CUDA_VISIBLE_DEVICES")
    permitted=set(visible.split(",")) if visible is not None else None
    requested=None if a.gpus=="auto" else set(a.gpus.split(","))
    allowed=[(i,u) for i,u,_,_ in inventory()
             if (permitted is None or str(i) in permitted or u in permitted)
             and (requested is None or str(i) in requested)]
    if not allowed:
        raise SystemExit("No requested GPUs within CUDA visibility")
    run=Path(a.output_dir or f"logs/smol135m-{datetime.now():%Y%m%d-%H%M%S}").resolve()
    run.mkdir(parents=True,exist_ok=False)
    tasks=queue.Queue()
    for profile in a.profiles:
        tasks.put(profile)
    status={x:{"status":"queued"} for x in a.profiles}
    lock=threading.Lock()
    started=time.monotonic()

    def update(profile=None,**values):
        with lock:
            if profile:
                status[profile].update(values)
                print(profile,status[profile],flush=True)
            data={"total":len(status),"finished":sum(x["status"] in ("passed","failed") for x in status.values()),
                  "elapsed_seconds":time.monotonic()-started,"jobs":status}
            temp=run/"status.tmp"
            temp.write_text(json.dumps(data,indent=2))
            temp.replace(run/"status.json")
    update()
    print("Available GPU slots:",len(allowed),flush=True)

    def worker(card):
        index,uuid=card
        locks=Path.home()/".cache"/"aslm-gpu-locks"
        locks.mkdir(parents=True,exist_ok=True)
        deadline=time.monotonic()+a.wait_seconds
        with (locks/(uuid+".lock")).open("w") as f:
            while not tasks.empty() and time.monotonic()<deadline:
                try:
                    fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:
                    time.sleep(5)
                    continue
                try:
                    if busy(uuid,a.gpu_memory_limit):
                        time.sleep(5)
                        continue
                    try:
                        name=tasks.get_nowait()
                    except queue.Empty:
                        break
                    update(name,status="running")
                    print(f"START {name} on allocated GPU slot {index}",flush=True)
                    cmd=[sys.executable,"-u","-m","aslm.smol_benchmark","--device","cuda:0",
                         "--dtype",a.dtype,"--limit",str(a.limit),"--tokens",str(a.tokens),
                         "--repeats",str(a.repeats),"--output",str(run/(name+".json"))]+PROFILES[name]
                    if a.save_models and name!="full64":
                        cmd += ["--save-model",str(run/(name+"-model"))]
                    try:
                        with (run/(name+".log")).open("w") as log:
                            rc=subprocess.run(cmd,cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=uuid,
                                              PYTHONUNBUFFERED="1"),stdout=log,stderr=subprocess.STDOUT).returncode
                        if rc==0:
                            choice=[sys.executable,"-u","-m","aslm.smol_choice","--device","cuda:0",
                                    "--dtype",a.dtype,"--limit",str(a.limit),
                                    "--output",str(run/(name+"-choice.json"))]+PROFILES[name]
                            update(name,status="running",phase="choice")
                            with (run/(name+"-choice.log")).open("w") as log:
                                rc=subprocess.run(choice,cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=uuid,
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
