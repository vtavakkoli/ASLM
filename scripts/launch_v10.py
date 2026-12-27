#!/usr/bin/env python3
"""Train native spectral/dense controls, then evaluate the same checkpoints.

Uses only allocated/visible idle CUDA devices with cooperative locks. CPU
benchmarks run one at a time after the GPU queue, with requested thread caps.
"""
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
from launch import inventory, busy, ROOT

VARIANTS=("native-learned","native-fixed","dense-matched","dense-full")
FAMILIES=("smol","qwen")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--campaign",choices=("smoke","full","pretrained"),default="smoke")
    p.add_argument("--models",nargs="+",choices=FAMILIES,default=list(FAMILIES))
    p.add_argument("--variants",nargs="+",choices=VARIANTS,default=list(VARIANTS))
    p.add_argument("--seeds",type=int,nargs="+")
    p.add_argument("--train-tokens",type=int,nargs="+",help="checkpoint milestones (default 5M and 10M)")
    p.add_argument("--train-context",type=int)
    p.add_argument("--batch",type=int,default=2)
    p.add_argument("--k",type=int,choices=range(8,65,8),default=32)
    p.add_argument("--gpus",default="auto",help="allocated physical indices, auto, or none (CPU only)")
    p.add_argument("--precision",choices=("bfloat16","float32"),default="bfloat16")
    p.add_argument("--eval-dtypes",nargs="+",choices=("bfloat16","float32"),default=["bfloat16"])
    p.add_argument("--cpu-threads",type=int,nargs="+",default=[8])
    p.add_argument("--gpu-threads",type=int,default=4)
    p.add_argument("--corpus",choices=("synthetic","wikitext103"))
    p.add_argument("--suite",choices=("fast50","all"))
    p.add_argument("--limit",type=int)
    p.add_argument("--windows",type=int)
    p.add_argument("--context",type=int)
    p.add_argument("--prompts",type=int)
    p.add_argument("--tokens",type=int)
    p.add_argument("--repeats",type=int)
    p.add_argument("--folds",type=int,nargs="+",default=[1])
    p.add_argument("--calibration-windows",type=int)
    p.add_argument("--include-pretrained",action="store_true")
    p.add_argument("--skip-cpu",action="store_true")
    p.add_argument("--skip-gpu-eval",action="store_true")
    p.add_argument("--v09-checkpoint",help="optional saved V0.9 packed column model to audit")
    p.add_argument("--wait-seconds",type=int,default=3600)
    p.add_argument("--gpu-memory-limit",type=float,default=512)
    p.add_argument("--output-dir")
    a=p.parse_args()
    smoke=a.campaign=="smoke"
    seeds=a.seeds or ([42] if smoke else [42,43])
    milestones=sorted(set(a.train_tokens or ([1024] if smoke else [5_000_000,10_000_000])))
    train_context=a.train_context or (32 if smoke else 256)
    corpus=a.corpus or ("synthetic" if smoke else "wikitext103")
    suite=a.suite or ("fast50" if smoke else "all")
    limit=a.limit or (3 if smoke else 50)
    windows=a.windows or (3 if smoke else 50)
    context=a.context or (32 if smoke else 128)
    prompts=a.prompts or (1 if smoke else 5)
    tokens=a.tokens or (8 if smoke else 64)
    repeats=a.repeats or (1 if smoke else 3)
    calibration=a.calibration_windows or (8 if smoke else 128)
    if min(milestones[0],train_context-1,a.batch,min(a.cpu_threads),a.gpu_threads,limit,windows,
           context-1,prompts,tokens,repeats,a.wait_seconds)<1 or limit>50 or prompts>windows or calibration<8 or min(a.folds)<0:
        p.error("invalid experiment dimensions")
    for x in (a.models,a.variants,seeds,a.eval_dtypes,a.cpu_threads,a.folds):
        if len(set(x))!=len(x): p.error("duplicate experiment dimension")
    if a.gpus=="none" and a.skip_cpu or a.skip_cpu and a.skip_gpu_eval:
        p.error("no evaluation device selected")
    allowed=[]
    if a.gpus!="none":
        visible=os.environ.get("CUDA_VISIBLE_DEVICES")
        permitted=set(visible.split(",")) if visible is not None else None
        requested=None if a.gpus=="auto" else set(a.gpus.split(","))
        allowed=[(i,u) for i,u,_,_ in inventory()
                 if (permitted is None or str(i) in permitted or u in permitted)
                 and (requested is None or str(i) in requested)]
        if not allowed:
            p.error("no requested GPU within CUDA visibility; use --gpus none for CPU only")
    run=Path(a.output_dir or f"logs/aslm-v10-{a.campaign}-{datetime.now():%Y%m%d-%H%M%S}").resolve()
    run.mkdir(parents=True,exist_ok=False)
    jobs={};stages={x:[] for x in ("audit-cpu","audit-gpu","train","gpu","cpu")}
    def add(name,stage,module,flags,threads,deps=()):
        if name in jobs: raise ValueError(f"duplicate job {name}")
        jobs[name]={"status":"queued","stage":stage,"dependencies":list(deps),
                    "command":[sys.executable,"-u","-m",module]+[str(x) for x in flags]
                              +["--threads",str(threads),"--output",str(run/(name+".json"))],
                    "threads":threads}
        stages[stage].append(name)
    audit_args=["--checkpoint",str(Path(a.v09_checkpoint).resolve())] if a.v09_checkpoint else []
    if not a.skip_cpu:
        add("audit-cpu","audit-cpu","aslm.v10_audit",["--device","cpu"]+audit_args,a.cpu_threads[0])
    if allowed:
        add("audit-cuda","audit-gpu","aslm.v10_audit",["--device","cuda:0"]+audit_args,a.gpu_threads)
    audit_deps=tuple(stages["audit-cpu"]+stages["audit-gpu"])
    train_device="cuda:0" if allowed else "cpu"
    train_threads=a.gpu_threads if allowed else a.cpu_threads[0]
    common=["--corpus",corpus,"--suite",suite,"--limit",limit,"--windows",windows,"--context",context,
            "--prompts",prompts,"--tokens",tokens,"--repeats",repeats]
    def evaluations(prefix,source,deps,controller=False):
        for fold in a.folds:
            filename=run/(prefix+f"-fold{fold}-controller.json")
            fit_job=None
            for device,threads,stage in ([("cuda:0",a.gpu_threads,"gpu")] if allowed and not a.skip_gpu_eval else [])+(
                    [("cpu",n,"cpu") for n in a.cpu_threads] if not a.skip_cpu else []):
                for dtype in a.eval_dtypes:
                    suffix="cuda" if stage=="gpu" else f"cpu-t{threads}"
                    name=f"{prefix}-fold{fold}-{dtype}-{suffix}"
                    flags=source+common+["--device",device,"--dtype",dtype,"--fold",fold]
                    needed=list(deps)
                    if controller:
                        flags+=["--controller-file",filename,"--calibration-windows",calibration]
                        if fit_job is None:
                            flags+=["--fit-controller"];fit_job=name
                        else:
                            needed.append(fit_job)
                    add(name,stage,"aslm.v10_benchmark",flags,threads,needed)
    if a.campaign!="pretrained":
        for family in a.models:
            for seed in seeds:
                for variant in a.variants:
                    prefix=f"{family}-{variant}-k{a.k}-seed{seed}"
                    checkpoint=run/(prefix+"-checkpoint")
                    flags=["--model",family,"--variant",variant,"--device",train_device,
                           "--precision",a.precision,"--tokens",milestones[-1],"--milestones",*milestones,
                           "--context",train_context,"--batch",a.batch,"--k",a.k,"--seed",seed,
                           "--corpus",corpus,"--checkpoint",checkpoint]
                    if smoke: flags+=["--tiny"]
                    add(prefix+"-train","train","aslm.v10_train",flags,train_threads,audit_deps)
                    for n in milestones:
                        evaluations(prefix+f"-{n}",["--checkpoint",str(checkpoint)+f"-{n}"],
                                    (prefix+"-train",),variant=="native-learned")
    if a.campaign=="pretrained" or a.include_pretrained:
        for family in a.models:
            for variant in ("pretrained-dense","pretrained-spectral"):
                evaluations(f"{family}-{variant}-k{a.k}",["--model",family,"--variant",variant,"--k",a.k],audit_deps)
    lock=threading.Lock();start=time.monotonic()
    def update(name=None,**values):
        with lock:
            if name:
                jobs[name].update(values)
                print(f"{name}: {jobs[name]['status']}",flush=True)
            public={n:{k:v for k,v in j.items() if k not in ("command",)} for n,j in jobs.items()}
            done=sum(j["status"] in ("passed","failed","blocked") for j in jobs.values())
            data={"campaign":a.campaign,"total":len(jobs),"finished":done,
                  "elapsed_seconds":time.monotonic()-start,"jobs":public}
            tmp=run/"status.tmp";tmp.write_text(json.dumps(data,indent=2));tmp.replace(run/"status.json")
    update()
    print(f"Results: {run}\nPlanned jobs: {len(jobs)}; allocated GPU slots: {len(allowed)}",flush=True)
    def execute(name,uuid=None):
        j=jobs[name];tick=time.monotonic()
        update(name,status="running")
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=uuid or "",PYTHONUNBUFFERED="1",
                 OMP_NUM_THREADS=str(j["threads"]),MKL_NUM_THREADS=str(j["threads"]))
        try:
            with (run/(name+".log")).open("w") as log:
                code=subprocess.run(j["command"],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT).returncode
            update(name,status="passed" if code==0 else "failed",exit_code=code,seconds=time.monotonic()-tick)
        except Exception as e:
            update(name,status="failed",reason=type(e).__name__,seconds=time.monotonic()-tick)
    def ready(name):
        dep=[jobs[d]["status"] for d in jobs[name]["dependencies"]]
        if any(s in ("failed","blocked") for s in dep):
            update(name,status="blocked",reason="dependency failed")
            return False
        return all(s=="passed" for s in dep)
    def cpu_stage(names):
        for name in names:
            if ready(name): execute(name)
            elif jobs[name]["status"]=="queued": update(name,status="blocked",reason="dependency unavailable")
    def gpu_stage(names):
        if not names:return
        pending=queue.Queue()
        for name in names:pending.put(name)
        def worker(card):
            _,uuid=card
            locks=Path.home()/".cache"/"aslm-gpu-locks";locks.mkdir(parents=True,exist_ok=True)
            deadline=time.monotonic()+a.wait_seconds
            with (locks/(uuid+".lock")).open("w") as f:
                while not pending.empty() and time.monotonic()<deadline:
                    try:
                        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    except BlockingIOError:
                        time.sleep(3);continue
                    try:
                        if busy(uuid,a.gpu_memory_limit):
                            time.sleep(3);continue
                        try:name=pending.get_nowait()
                        except queue.Empty:break
                        if ready(name):
                            execute(name,uuid);deadline=time.monotonic()+a.wait_seconds
                        elif jobs[name]["status"]=="queued":
                            pending.put(name)
                            time.sleep(1)
                        pending.task_done()
                    finally:
                        fcntl.flock(f,fcntl.LOCK_UN)
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(allowed)) as pool:
            list(pool.map(worker,allowed))
        for name in names:
            if jobs[name]["status"]=="queued":update(name,status="blocked",reason="no idle GPU or dependency before timeout")
    cpu_stage(stages["audit-cpu"])
    gpu_stage(stages["audit-gpu"])
    (gpu_stage if allowed else cpu_stage)(stages["train"])
    gpu_stage(stages["gpu"])
    cpu_stage(stages["cpu"])
    print(f"Results: {run}",flush=True)
    if any(j["status"]!="passed" for j in jobs.values()):raise SystemExit(1)


if __name__=="__main__":
    main()
