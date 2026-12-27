#!/usr/bin/env python3
"""Optimize existing native ASLM and train independent Delta–Spectral Hybrid LM."""
import argparse
from concurrent.futures import ThreadPoolExecutor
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
from cpu_schedule_v11 import discover_topology,parallel_cpu_stage,affinity_command


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--campaign",choices=("optimize-screen","optimize-confirm","delta-smoke","delta-full"),default="optimize-screen")
    p.add_argument("--source-run",help="finished V0.10 native run directory")
    p.add_argument("--model",choices=("smol","qwen"),default="smol")
    p.add_argument("--variants",nargs="+",choices=("delta-spectral","delta-dense-matched","delta-dense-full"),
                   default=["delta-spectral","delta-dense-matched","delta-dense-full"])
    p.add_argument("--seeds",type=int,nargs="+");p.add_argument("--checkpoint-tokens",type=int,default=10_000_000)
    p.add_argument("--train-tokens",type=int,nargs="+")
    p.add_argument("--train-context",type=int);p.add_argument("--batch",type=int,default=2)
    p.add_argument("--k",type=int,default=32);p.add_argument("--rank",type=int,default=32)
    p.add_argument("--attention-every",type=int,default=4);p.add_argument("--chunk",type=int,default=32)
    p.add_argument("--precision",choices=("float32","bfloat16"),default="bfloat16")
    p.add_argument("--eval-dtypes",nargs="+",choices=("float32","bfloat16"))
    p.add_argument("--cpu-threads",type=int,nargs="+");p.add_argument("--gpu-threads",type=int,default=4)
    p.add_argument("--cpu-workers",type=int,default=1,help="parallel pinned CPU screening workers (screen/smoke only)")
    p.add_argument("--cpu-backends",nargs="+",choices=("reference","cpu-native","int8"))
    p.add_argument("--gpu-backends",nargs="+",choices=("reference","cuda-gather","cuda-fused","int8"))
    p.add_argument("--delta-backends",nargs="+",choices=("torch","triton"),default=["torch","triton"])
    p.add_argument("--gpus",default="auto");p.add_argument("--skip-cpu",action="store_true");p.add_argument("--skip-gpu-eval",action="store_true")
    p.add_argument("--suite",choices=("fast50","all"));p.add_argument("--limit",type=int);p.add_argument("--windows",type=int)
    p.add_argument("--context",type=int);p.add_argument("--prompts",type=int);p.add_argument("--tokens",type=int);p.add_argument("--repeats",type=int)
    p.add_argument("--fold",type=int);p.add_argument("--wait-seconds",type=int,default=3600)
    p.add_argument("--gpu-memory-limit",type=float,default=512);p.add_argument("--output-dir")
    p.add_argument("--dry-run",action="store_true",help="print planned job count without starting jobs")
    a=p.parse_args()
    native=a.campaign.startswith("delta");smoke=a.campaign=="delta-smoke";screen=a.campaign=="optimize-screen"
    short=smoke or screen
    seeds=a.seeds or ([42] if short else [42,43])
    threads=a.cpu_threads or ([1,4,8,16] if screen else [8])
    dtypes=a.eval_dtypes or (["float32","bfloat16"] if screen else ["bfloat16"])
    cpu_modes=a.cpu_backends or (["reference","cpu-native"] if native else ["reference","cpu-native","int8"])
    gpu_modes=a.gpu_backends or (["reference","cuda-gather"] if native else ["reference","cuda-gather","cuda-fused","int8"])
    fold=a.fold if a.fold is not None else (1 if short else 2)
    suite=a.suite or ("fast50" if short else "all")
    limit=a.limit or (2 if smoke else 10 if screen else 50)
    windows=a.windows or (2 if smoke else 8 if screen else 50)
    context=a.context or (16 if smoke else 128)
    prompts=a.prompts or (1 if smoke else 2 if screen else 5)
    tokens=a.tokens or (2 if smoke else 32 if screen else 64)
    repeats=a.repeats or (1 if smoke else 3)
    milestones=sorted(set(a.train_tokens or ([64,128] if smoke else [5_000_000,10_000_000])))
    train_context=a.train_context or (16 if smoke else 256)
    corpus="synthetic" if smoke else "wikitext103"
    if min(milestones[0],train_context-1,a.batch,min(threads),a.gpu_threads,limit,windows,context-1,prompts,tokens,repeats,a.wait_seconds)<1 or limit>50 or prompts>windows or fold<0:
        p.error("invalid experiment dimensions")
    for x in (seeds,threads,dtypes,cpu_modes,gpu_modes,a.delta_backends,a.variants):
        if len(set(x))!=len(x):p.error("duplicate experiment dimension")
    if a.gpus=="none" and a.skip_cpu or a.skip_cpu and a.skip_gpu_eval:p.error("no evaluation device")
    if a.cpu_workers<1:p.error("--cpu-workers must be positive")
    if a.cpu_workers>1 and (not short or a.skip_cpu):
        p.error("parallel CPU workers are for screening/smoke only; confirmation runs serially")
    cpu_nodes=None
    if a.cpu_workers>1:
        try:
            cpu_nodes=discover_topology()
            if max(threads)>sum(map(len,cpu_nodes.values())):
                p.error("CPU thread count exceeds accessible physical cores")
            # Validate the taskset dependency before any work begins.
            affinity_command([],next(iter(cpu_nodes.values()))[:1])
        except (RuntimeError,ValueError,OSError) as exc:p.error(str(exc))
    allowed=[]
    if a.gpus!="none":
        visible=os.environ.get("CUDA_VISIBLE_DEVICES")
        permitted=set(visible.split(",")) if visible is not None else None
        requested=None if a.gpus=="auto" else set(a.gpus.split(","))
        if a.dry_run:
            allowed=[(0,"dry-run")]
        else:
            allowed=[(i,u) for i,u,_,_ in inventory() if (permitted is None or str(i) in permitted or u in permitted)
                     and (requested is None or str(i) in requested)]
        if not allowed:p.error("no requested GPUs within CUDA visibility")
    run=Path(a.output_dir or f"logs/aslm-v11-{a.campaign}-{datetime.now():%Y%m%d-%H%M%S}").resolve()
    jobs={};stages={k:[] for k in ("audit-cpu","audit-gpu","train","gpu","cpu")}
    def add(name,stage,module,flags,nthreads,deps=()):
        if name in jobs:raise ValueError(f"duplicate job {name}")
        jobs[name]={"status":"queued","stage":stage,"dependencies":list(deps),"threads":nthreads,
                    "command":[sys.executable,"-u","-m",module]+[str(x) for x in flags]
                             +["--threads",str(nthreads),"--output",str(run/(name+".json"))]}
        stages[stage].append(name)
    if not a.skip_cpu:add("audit-cpu","audit-cpu","aslm.v11_audit",["--device","cpu"],threads[0])
    if allowed:add("audit-cuda","audit-gpu","aslm.v11_audit",["--device","cuda:0"],a.gpu_threads)
    audit_deps=tuple(stages["audit-cpu"]+stages["audit-gpu"])
    common=["--corpus",corpus,"--suite",suite,"--limit",limit,"--windows",windows,"--context",context,
            "--prompts",prompts,"--tokens",tokens,"--repeats",repeats,"--fold",fold]

    def evals(prefix,checkpoint,spectral,deps):
        targets=[]
        if allowed and not a.skip_gpu_eval:targets.append(("cuda:0",a.gpu_threads,"gpu",gpu_modes))
        if not a.skip_cpu:targets.extend(("cpu",n,"cpu",cpu_modes) for n in threads)
        for device,n,stage,modes in targets:
            for dtype in dtypes:
                for mode in modes:
                    if not spectral and mode not in ("reference","int8"):continue
                    delta_backends=(a.delta_backends if native and stage=="gpu" else ["torch"])
                    for delta in delta_backends:
                        # Pair delta recurrence backends at the reference projection,
                        # and evaluate the fast recurrence with optimized projections.
                        if native and stage=="gpu" and mode!="reference" and delta!=a.delta_backends[-1]:continue
                        name=f"{prefix}-{mode}-delta{delta}-fold{fold}-{dtype}-"+("cuda" if stage=="gpu" else f"cpu-t{n}")
                        flags=["--checkpoint",checkpoint,"--device",device,"--dtype",dtype,"--backend",mode,
                               "--delta-backend",delta]+common
                        # Profiling in screen is separate warm microbench timing,
                        # not instrumented end-to-end throughput.
                        if screen and spectral:flags+=["--profile"]
                        add(name,stage,"aslm.v11_benchmark",flags,n,deps)
    if native:
        train_device="cuda:0" if allowed else "cpu"
        train_threads=a.gpu_threads if allowed else threads[0]
        for seed in seeds:
            for variant in a.variants:
                prefix=f"{a.model}-{variant}-k{a.k}-seed{seed}"
                cp=run/(prefix+"-checkpoint")
                flags=["--model",a.model,"--variant",variant,"--device",train_device,"--precision",a.precision,
                       "--tokens",milestones[-1],"--milestones",*milestones,"--context",train_context,"--batch",a.batch,
                       "--corpus",corpus,"--seed",seed,"--k",a.k,"--rank",a.rank,"--attention-every",a.attention_every,
                       "--chunk",a.chunk,"--checkpoint",cp]
                if smoke:flags+=["--tiny"]
                add(prefix+"-train","train","aslm.v11_delta_train",flags,train_threads,audit_deps)
                for n in milestones:evals(prefix+f"-{n}",str(cp)+f"-{n}",variant=="delta-spectral",(prefix+"-train",))
    else:
        if not a.source_run:p.error("optimization needs --source-run")
        source=Path(a.source_run).resolve()
        for seed in seeds:
            for variant in ("native-fixed","dense-matched","dense-full"):
                prefix=f"{a.model}-{variant}-k{a.k}-seed{seed}"
                cp=source/(prefix+f"-checkpoint-{a.checkpoint_tokens}")
                if not (cp/"metadata.json").is_file() and not a.dry_run:p.error(f"checkpoint missing: {cp.name}")
                evals(prefix+f"-{a.checkpoint_tokens}",cp,variant=="native-fixed",audit_deps)
    if a.dry_run:
        print(json.dumps({"total":len(jobs),"stages":{k:len(v) for k,v in stages.items()},
                          "cpu_workers":a.cpu_workers,"cpu_physical_cores_by_node":{k:len(v) for k,v in (cpu_nodes or {}).items()}},indent=2));return
    run.mkdir(parents=True,exist_ok=False)
    guard=threading.Lock();start=time.monotonic()
    def update(name=None,**values):
        with guard:
            if name:
                jobs[name].update(values);print(f"{name}: {jobs[name]['status']}",flush=True)
            data={"campaign":a.campaign,"total":len(jobs),"finished":sum(j["status"] in ("passed","failed","blocked") for j in jobs.values()),
                  "elapsed_seconds":time.monotonic()-start,"cpu_workers":a.cpu_workers,
                  "cpu_physical_cores_by_node":{k:len(v) for k,v in (cpu_nodes or {}).items()},
                  "jobs":{n:{k:v for k,v in j.items() if k!="command"} for n,j in jobs.items()}}
            temp=run/"status.tmp";temp.write_text(json.dumps(data,indent=2));temp.replace(run/"status.json")
    update();print(f"Results: {run}\nPlanned jobs: {len(jobs)}; allocated GPU slots: {len(allowed)}",flush=True)
    def execute(name,uuid=None,cores=None):
        j=jobs[name];tick=time.monotonic()
        update(name,status="running",**({"cpu_affinity":list(cores),"measurement_context":"parallel-cpu-screen"} if cores else {}))
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=uuid or "",PYTHONUNBUFFERED="1",
                 OMP_NUM_THREADS=str(j["threads"]),MKL_NUM_THREADS=str(j["threads"]))
        try:
            command=j["command"]
            # Avoid inheriting screening markers into isolated jobs.
            env.pop("ASLM_CPU_SCREEN_WORKERS",None)
            if cores:
                command=affinity_command(command,cores)
                env["ASLM_CPU_SCREEN_WORKERS"]=str(a.cpu_workers)
                for key in ("OPENBLAS_NUM_THREADS","BLIS_NUM_THREADS","NUMEXPR_NUM_THREADS","RAYON_NUM_THREADS"):
                    env[key]=str(j["threads"])
                env["TOKENIZERS_PARALLELISM"]="false"
                for key in ("GOMP_CPU_AFFINITY","KMP_AFFINITY","OMP_PLACES","OMP_PROC_BIND"):
                    env.pop(key,None)
            with (run/(name+".log")).open("w") as log:
                code=subprocess.run(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT).returncode
            update(name,status="passed" if code==0 else "failed",exit_code=code,seconds=time.monotonic()-tick)
        except Exception as e:update(name,status="failed",reason=type(e).__name__,seconds=time.monotonic()-tick)
    def ready(name):
        dep=[jobs[d]["status"] for d in jobs[name]["dependencies"]]
        if any(s in ("failed","blocked") for s in dep):
            update(name,status="blocked",reason="dependency failed");return False
        return all(s=="passed" for s in dep)
    def cpu_stage(names):
        for name in names:
            if ready(name):execute(name)
            elif jobs[name]["status"]=="queued":update(name,status="blocked",reason="dependency unavailable")
    def gpu_stage(names):
        if not names:return
        pending=queue.Queue()
        for name in names:pending.put(name)
        def worker(card):
            _,uuid=card
            locks=Path.home()/".cache"/"aslm-gpu-locks";locks.mkdir(parents=True,exist_ok=True)
            deadline=time.monotonic()+a.wait_seconds
            with (locks/(uuid+".lock")).open("w") as lock:
                while not pending.empty() and time.monotonic()<deadline:
                    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    except BlockingIOError:time.sleep(3);continue
                    try:
                        if busy(uuid,a.gpu_memory_limit):time.sleep(3);continue
                        try:name=pending.get_nowait()
                        except queue.Empty:break
                        if ready(name):execute(name,uuid);deadline=time.monotonic()+a.wait_seconds
                        elif jobs[name]["status"]=="queued":pending.put(name);time.sleep(1)
                        pending.task_done()
                    finally:fcntl.flock(lock,fcntl.LOCK_UN)
        with ThreadPoolExecutor(max_workers=len(allowed)) as ex:list(ex.map(worker,allowed))
        for name in names:
            if jobs[name]["status"]=="queued":update(name,status="blocked",reason="no idle GPU or dependency before timeout")
    cpu_stage(stages["audit-cpu"]);gpu_stage(stages["audit-gpu"])
    (gpu_stage if allowed else cpu_stage)(stages["train"])
    gpu_stage(stages["gpu"])
    if cpu_nodes:
        ready_names=[]
        for name in stages["cpu"]:
            if ready(name):ready_names.append(name)
            elif jobs[name]["status"]=="queued":update(name,status="blocked",reason="dependency unavailable")
        print(f"CPU screening: {a.cpu_workers} concurrent workers, "
              f"{sum(map(len,cpu_nodes.values()))} available physical cores, {len(cpu_nodes)} NUMA groups",flush=True)
        parallel_cpu_stage(ready_names,jobs,cpu_nodes,a.cpu_workers,lambda name,cores:execute(name,cores=cores))
    else:cpu_stage(stages["cpu"])
    print(f"Results: {run}",flush=True)
    if any(j["status"]!="passed" for j in jobs.values()):raise SystemExit(1)


if __name__=="__main__":main()
