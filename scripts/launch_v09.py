#!/usr/bin/env python3
"""Schedule screening, long matched training, native scratch and profiling jobs."""
import argparse
import concurrent.futures
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time
from launch import inventory,busy,ROOT


def profiles(campaign,short_steps):
    out={}
    for k in (16,24,32,40,48):
        out[f"topk{k}"]=["--layout","topk","--k",str(k),"--steps","0","--activation-dtype","float32"]
        out[f"columns{k}"]=["--k",str(k),"--steps","0","--activation-dtype","float32"]
    out.update({
      "profile-topk32":["--layout","topk","--k","32","--steps","0","--profile-tokens","4"],
      "profile-columns32":["--k","32","--steps","0","--profile-tokens","4","--activation-dtype","float32"],
      "profile-int8-bf16":["--k","32","--steps","0","--dtype","bfloat16","--activation-dtype","bfloat16","--profile-tokens","4"],
      "profile-bf16-bf16":["--k","32","--steps","0","--codec","bfloat16","--dtype","bfloat16","--activation-dtype","bfloat16","--profile-tokens","4"],
      "dense-bf16":["--mode","reference","--dtype","bfloat16","--steps","0","--profile-tokens","4"],
      "progressive48":["--k","48","--progressive-tol","0.05","--nested","--steps",str(short_steps),"--profile-tokens","4"],
      "persistent32":["--k","32","--scope","all","--persistent","--steps",str(short_steps),"--profile-tokens","4"],
      "dense-distill-short":["--mode","dense-distill","--steps",str(short_steps)],
      "distill32-short":["--k","32","--steps",str(short_steps)],
      "distill48-short":["--k","48","--steps",str(short_steps)],
    })
    if campaign=="screen":
        return out
    # A matched dense control at each schedule. All use identical windows and
    # objective; the training count is a real optimizer-step count.
    if campaign=="smoke":
        out={"topk16":out["topk16"],"columns32":out["columns32"],
             "profile-int8-bf16":out["profile-int8-bf16"],"profile-bf16-bf16":out["profile-bf16-bf16"],
             "dense-distill-short":out["dense-distill-short"],"distill32-short":out["distill32-short"],
             "progressive48":out["progressive48"],"persistent32":out["persistent32"]}
        schedules=()
        scratch_steps=short_steps
    else:
        schedules=(500,1000,5000)
        scratch_steps=5000
        # Do not repeat exactly the same short schedule under two names.
        if short_steps in schedules:
            for n in ("dense-distill-short","distill32-short","distill48-short"):
                out.pop(n,None)
    for steps in schedules:
        for name,extra in (("dense-distill",["--mode","dense-distill"]),("distill32",["--k","32"]),("distill48",["--k","48"])):
            out[f"{name}-{steps}"]=extra+["--steps",str(steps)]
    out["native-scratch32"]=["--mode","scratch","--scope","all","--k","32","--steps",str(scratch_steps),"--nested"]
    if campaign=="all":
        out["native-scratch48"]=["--mode","scratch","--scope","all","--k","48","--steps",str(scratch_steps)]
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--campaign",choices=("smoke","screen","all"),default="screen")
    p.add_argument("--profiles",nargs="+",help="subset of the selected campaign")
    p.add_argument("--gpus",default="auto")
    p.add_argument("--dtype",choices=("float32","bfloat16"),default="float32")
    p.add_argument("--short-steps",type=int)
    p.add_argument("--train-windows",type=int,help="optional fixed corpus window count, repeated across longer schedules")
    p.add_argument("--scratch-size",choices=("tiny","smol"),default="tiny")
    p.add_argument("--suite",choices=("fast50","all"),default="all")
    p.add_argument("--corpus",choices=("wikitext","synthetic"),default="wikitext")
    p.add_argument("--limit",type=int,default=50)
    p.add_argument("--context",type=int,default=128)
    p.add_argument("--windows",type=int,default=50)
    p.add_argument("--calibration",type=int,default=16)
    p.add_argument("--prompts",type=int,default=5)
    p.add_argument("--tokens",type=int,default=64)
    p.add_argument("--repeats",type=int,default=2)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--wait-seconds",type=int,default=1800)
    p.add_argument("--gpu-memory-limit",type=float,default=512)
    p.add_argument("--save-models",action="store_true")
    p.add_argument("--output-dir")
    a=p.parse_args()
    short=a.short_steps if a.short_steps is not None else (2 if a.campaign=="smoke" else 500)
    all_profiles=profiles(a.campaign,short)
    names=a.profiles or list(all_profiles)
    if len(set(names))!=len(names) or not set(names)<=set(all_profiles):
        p.error("valid unique profiles: "+", ".join(all_profiles))
    if short<1 or min(a.limit,a.context,a.windows,a.calibration,a.prompts,a.tokens,a.repeats,a.wait_seconds)<1 or a.limit>50 or a.prompts>a.windows:
        p.error("invalid experiment settings")
    visible=os.environ.get("CUDA_VISIBLE_DEVICES")
    permitted=set(visible.split(",")) if visible is not None else None
    requested=None if a.gpus=="auto" else set(a.gpus.split(","))
    allowed=[(i,u) for i,u,_,_ in inventory()
             if (permitted is None or str(i) in permitted or u in permitted)
             and (requested is None or str(i) in requested)]
    if not allowed:
        raise SystemExit("No requested GPU within CUDA visibility")
    run=Path(a.output_dir or f"logs/aslm-v09-{datetime.now():%Y%m%d-%H%M%S}").resolve()
    run.mkdir(parents=True,exist_ok=False)
    tasks=queue.Queue()
    for name in names:
        tasks.put(name)
    status={x:{"status":"queued"} for x in names}
    guard=threading.Lock();start=time.monotonic()

    def update(name=None,**values):
        with guard:
            if name:
                status[name].update(values)
                print(name,status[name],flush=True)
            data={"total":len(status),"finished":sum(x["status"] in ("passed","failed") for x in status.values()),
                  "elapsed_seconds":time.monotonic()-start,"jobs":status}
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
                    tick=time.monotonic()
                    update(name,status="running");print(f"START {name} on allocated slot {index}",flush=True)
                    cmd=[sys.executable,"-u","-m","aslm.v09_benchmark","--device","cuda:0",
                         "--dtype",a.dtype,"--backend","cuda","--activation-dtype","float32","--suite",a.suite,"--corpus",a.corpus,"--limit",str(a.limit),
                         "--calibration",str(a.calibration),"--context",str(a.context),"--windows",str(a.windows),
                         "--prompts",str(a.prompts),"--tokens",str(a.tokens),"--repeats",str(a.repeats),
                         "--seed",str(a.seed),"--scratch-size",a.scratch_size,"--output",str(run/(name+".json"))]+all_profiles[name]
                    if a.train_windows is not None:
                        cmd+=["--train-windows",str(a.train_windows)]
                    if a.save_models and name!="dense-bf16":
                        cmd+=["--save-model",str(run/(name+"-model"))]
                    try:
                        with (run/(name+".log")).open("w") as log:
                            rc=subprocess.run(cmd,cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=uuid,
                                              PYTHONUNBUFFERED="1"),stdout=log,stderr=subprocess.STDOUT).returncode
                        update(name,status="passed" if rc==0 else "failed",exit_code=rc,seconds=time.monotonic()-tick)
                    except Exception:
                        update(name,status="failed",seconds=time.monotonic()-tick)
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
