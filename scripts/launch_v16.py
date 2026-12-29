#!/usr/bin/env python3
"""V16: forced all-FFN K7/K6/K4, independent GPU workers, bounded KD and Fast50."""
import argparse
from contextlib import ExitStack
from datetime import datetime
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from resume_v15_fast500 import reserve_devices, old_report_identity, read, sha256_file
from aslm.v13_protocol import CORE, write_json, retained_quality_rows
from aslm.v13_tasks import validate_manifest
from aslm.v15_parallel import cpu_layout


def execute(specs, deadline, *, progress=None):
    """Run isolated processes concurrently; never signal unrelated jobs."""
    procs=[]
    results={}
    try:
        for name,cmd,env,cores in specs:
            if time.monotonic() >= deadline:
                results[name]=124
                continue
            if cores and shutil.which("taskset"):
                cmd=["taskset","-c",",".join(map(str,cores)),*cmd]
            print(f"START {name}",flush=True)
            procs.append((name,subprocess.Popen(cmd,cwd=ROOT,env=env,start_new_session=True)))
        last=0.
        while procs:
            for name,p in procs[:]:
                rc=p.poll()
                if rc is not None:
                    print(f"END {name}: exit={rc}",flush=True)
                    results[name]=rc;procs.remove((name,p))
            if not procs:break
            now=time.monotonic()
            if now>=deadline:
                print("Stage time budget reached; stopping only V16 workers.",flush=True)
                break
            if now-last>=15:
                print(f"Running {len(procs)} jobs | stage budget remaining {(deadline-now)/60:.1f} min",flush=True)
                if progress:progress()
                last=now
            time.sleep(2)
    finally:
        survivors=[]
        for name,p in procs:
            if p.poll() is None:
                try:os.killpg(p.pid,signal.SIGTERM)
                except ProcessLookupError:pass
                survivors.append((name,p))
            results[name]=124
        for name,p in survivors:
            try:p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                try:os.killpg(p.pid,signal.SIGKILL)
                except ProcessLookupError:pass
                p.wait()
    return results


def quality_worker(config, run):
    from transformers import AutoTokenizer
    from aslm.v13_quality import evaluate
    from aslm.v14_campaign import compare_quality
    from aslm.v15_parallel import GPUWorkers,proxy_adapter
    cfg=read(config);meta=cfg["meta"]
    old=Path(cfg["source_run"])
    selected=read(run/"selected.json")
    patch=run/"candidate-patch.pt"
    devices=[tuple(r) for r in cfg["devices"]]
    cpus=cfg["cpus"];parent,_=cpu_layout(cpus,len(devices))
    tok=AutoTokenizer.from_pretrained(meta["model"],revision=meta["revision"],trust_remote_code=False)
    manifest_path=old/"fast50-manifest.json"
    manifest=read(manifest_path);validate_manifest(manifest)
    teacher=read(old/"teacher-fast50.json")
    protocol=teacher["protocol"]
    old_report_identity(teacher,meta,{"teacher_parameters":meta["parameters"]},
                        "teacher",manifest,protocol,None)
    if teacher.get("status")!="completed" or set(retained_quality_rows(teacher,teacher,manifest))!=set(CORE):
        raise RuntimeError("V15 teacher Fast50 result incomplete")
    if protocol["shots"]!=0 or protocol["dtype"]!=cfg["dtype"]:
        raise RuntimeError("unsupported benchmark protocol")
    shutil.copy2(manifest_path,run/"fast50-manifest.json")
    shutil.copy2(old/"teacher-fast50.json",run/"teacher-fast50.json")
    if hasattr(os,"sched_setaffinity"):os.sched_setaffinity(0,set(parent))
    with GPUWorkers(devices,cpus,cfg["threads_per_gpu"],meta,"candidate",patch,
                    protocol["max_context"],protocol["max_gen"]) as pool:
        gpu={"name":pool.info[0]["gpu"]}
        if gpu!=teacher.get("gpu") or pool.info[0]["parameters"]!=selected["parameters"]:
            raise RuntimeError("candidate GPU class/parameter count mismatch")
        proxy=proxy_adapter(pool,tok,protocol["max_context"],protocol["max_gen"])
        args=SimpleNamespace(manifest=str(run/"fast50-manifest.json"),
            output=str(run/"candidate-fast50.json"),threads=len(parent),dtype=protocol["dtype"],
            device="cpu",engine="reference",model=meta["model"],checkpoint=None,resume=False,
            fewshot=0,max_context=protocol["max_context"],max_gen=protocol["max_gen"])
        rc=evaluate(args,loaded=(None,tok,{**meta,"parameters":selected["parameters"]}),
            adapter_override=proxy,gpu_override=gpu,
            parallel_meta={"workers":len(devices),"candidate_patch_sha256":sha256_file(patch),
                           "teacher_report_reused":True,"source":"V15 matched Fast50"})
        if rc:raise RuntimeError("partial Fast50")
    write_json(run/"fast50-comparison.json",compare_quality(teacher,read(run/"candidate-fast50.json"),.04))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-run",type=Path)
    p.add_argument("--output-dir",type=Path)
    p.add_argument("--gpus",default="auto")
    p.add_argument("--hours",type=float,default=3.)
    p.add_argument("--eval-minutes",type=float,default=25.)
    p.add_argument("--ranks",nargs="+",type=int,choices=[7,6,4],default=[7,6,4])
    p.add_argument("--sync-tokens",type=int,default=1_000_000)
    p.add_argument("--local-steps",type=int,default=160)
    p.add_argument("--sync-steps",type=int,default=64)
    p.add_argument("--train-windows",type=int,default=512)
    p.add_argument("--calibration-windows",type=int,default=96)
    p.add_argument("--local-holdout",type=int,default=12)
    p.add_argument("--context",type=int,default=128)
    p.add_argument("--screen-windows",type=int,default=24)
    p.add_argument("--confirm-windows",type=int,default=64)
    p.add_argument("--threads-per-gpu",type=int,default=4)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--wait-seconds",type=int,default=600)
    p.add_argument("--gpu-memory-limit",type=float,default=512)
    p.add_argument("--quality-worker",type=Path,help=argparse.SUPPRESS)
    p.add_argument("--smoke-only",action="store_true")
    a=p.parse_args()
    if a.quality_worker:
        quality_worker(a.quality_worker,a.output_dir)
        return
    if not a.source_run or not a.output_dir:
        p.error("--source-run and --output-dir are required")
    if (a.hours*60<=a.eval_minutes or a.eval_minutes<5 or a.sync_tokens<1
        or a.local_steps<2 or a.sync_steps<2 or a.context<16 or a.threads_per_gpu<1
        or not 1<=a.local_holdout<a.calibration_windows<=a.train_windows
        or a.screen_windows<2 or a.confirm_windows<3 or len(set(a.ranks))!=len(a.ranks)):
        p.error("invalid budget, ranks, or training settings")
    source=a.source_run.resolve();run=a.output_dir.resolve()
    old=read(source/"status.json")
    if old["status"] not in ("completed","completed_not_qualified"):
        raise RuntimeError("finish V15 first")
    meta=old["teacher"]
    if len(meta["revision"])!=40:raise RuntimeError("teacher revision must be pinned")
    if not a.smoke_only:
        for f in ("teacher-fast50.json","fast50-manifest.json"):
            if not (source/f).is_file():raise RuntimeError("missing prior benchmark "+f)
    run.mkdir(parents=True,exist_ok=False)
    latest=ROOT/"logs"/"v16-latest.txt";latest.parent.mkdir(exist_ok=True)
    latest.write_text(str(run)+"\n")
    print(f"Results: {run}",flush=True)
    started=time.monotonic();end=started+a.hours*3600;train_end=end-a.eval_minutes*60
    state={"status":"running","stage":"reserve","ranks":a.ranks,"rank_results":[],
           "sync_tokens_target":a.sync_tokens,"hours":a.hours}
    def update(stage,**extra):
        state.update(stage=stage,elapsed_seconds=time.monotonic()-started,
                     remaining_seconds=max(0,end-time.monotonic()),**extra)
        write_json(run/"status.json",state)
    update("reserve")
    try:
        cpus=sorted(os.sched_getaffinity(0)) if hasattr(os,"sched_getaffinity") else list(range(os.cpu_count() or 1))
        with ExitStack() as stack:
            devices=reserve_devices(stack,a.gpus,a.gpu_memory_limit,a.wait_seconds,len(cpus))
            parent,shards=cpu_layout(cpus,len(devices))
            print(f"Reserved GPUs {[i for i,_ in devices]} | {len(cpus)} permitted CPU threads",flush=True)
            cfg={**vars(a),"source_run":str(source),"output_dir":str(run),"meta":meta,
                "dtype":meta["dtype"].removeprefix("torch."),"keep":min(16,a.context),
                "sync_tokens_per_rank":math.ceil(a.sync_tokens/len(a.ranks)),
                "devices":devices,"cpus":cpus}
            if a.smoke_only:
                cfg.update(train_windows=8,calibration_windows=8,local_holdout=2,
                           screen_windows=2,confirm_windows=3,local_steps=2)
            config=run/"config.json";write_json(config,cfg)
            def spec(name,phase,out,gpu=None,extra=()):
                cores=parent if gpu is None else shards[gpu]
                threads=min(len(cores),a.threads_per_gpu)
                env=dict(os.environ,PYTHONPATH=str(ROOT),PYTHONUNBUFFERED="1",
                         CUDA_VISIBLE_DEVICES="" if gpu is None else devices[gpu][1],
                         OMP_NUM_THREADS=str(threads),MKL_NUM_THREADS=str(threads),
                         RAYON_NUM_THREADS=str(len(cores)),TOKENIZERS_PARALLELISM="false")
                cmd=[sys.executable,"-u","-m","aslm.v16_campaign",phase,
                     "--config",str(config),"--output",str(out),"--threads",str(threads),*map(str,extra)]
                return name,cmd,env,cores
            update("prepare",gpus=[i for i,_ in devices],cpu_threads=len(cpus))
            if execute([spec("prepare","prepare",run)],train_end).get("prepare")!=0:
                raise RuntimeError("dataset preparation failed")
            # Real-GPU preflight before allocating all rank jobs.
            smoke=run/"smoke";smoke.mkdir()
            smoke_cfg={**cfg,"local_steps":2,"calibration_windows":min(8,cfg["calibration_windows"]),
                       "local_holdout":2}
            smoke_cfg_path=smoke/"config.json";write_json(smoke_cfg_path,smoke_cfg)
            job=spec("smoke-K7-layer1","local",smoke,0,("--rank",7,"--layers",0))
            job[1][job[1].index("--config")+1]=str(smoke_cfg_path)
            update("smoke")
            if execute([job],train_end).get(job[0])!=0:
                raise RuntimeError("GPU local spectral smoke failed")
            (smoke/"layer-00.pt").unlink()
            if a.smoke_only:
                update("complete",status="smoke_passed");return
            # Reserve at least half the training budget for end-to-end recovery.
            local_end=time.monotonic()+max(0,(train_end-time.monotonic())*.45)
            complete=[]
            for j,k in enumerate(a.ranks):
                folder=run/f"k{k}";folder.mkdir()
                update(f"local-k{k}")
                active=min(len(devices),24)
                jobs=[spec(f"K{k}-GPU{devices[g][0]}","local",folder,g,
                         ("--rank",k,"--layers",*range(g,24,active))) for g in range(active)]
                cutoff=time.monotonic()+max(0,(local_end-time.monotonic())/(len(a.ranks)-j))
                result=execute(jobs,cutoff,progress=lambda:update(f"local-k{k}",
                    local_completed=len(list(folder.glob("layer-*.json")))))
                if len(result)==len(jobs) and all(v==0 for v in result.values()) and len(list(folder.glob("layer-*.pt")))==24:
                    complete.append(k)
                else:
                    print(f"K{k}: incomplete local conversion; excluded",flush=True)
            if not complete:raise RuntimeError("no complete forced rank")
            # Separate rank candidates have no shared gradients: synchronize them concurrently.
            # When fewer GPUs are available, allocate equal budget per wave.
            update("sync",locally_complete=complete)
            n=len(devices)
            rank_rows=[]
            for first in range(0,len(complete),n):
                wave=complete[first:first+n]
                waves=math.ceil((len(complete)-first)/n)
                cutoff=time.monotonic()+max(0,(train_end-time.monotonic())/waves)
                jobs=[spec(f"sync-K{k}","sync",run/f"k{k}",g,
                          ("--rank",k,"--deadline",cutoff-45)) for g,k in enumerate(wave)]
                results=execute(jobs,cutoff,progress=lambda:update("sync"))
                for k in wave:
                    path=run/f"k{k}"/"rank.json"
                    if results.get(f"sync-K{k}")==0 and path.is_file():
                        rank_rows.append(read(path))
                update("sync",rank_results=rank_rows)
            from aslm.v16_ops import choose_rank
            selected=choose_rank(rank_rows)
            if selected is None:raise RuntimeError("no cache-valid complete rank")
            patch=run/"candidate-patch.pt"
            (run/f"k{selected['rank']}"/patch.name).replace(patch)
            write_json(run/"selected.json",selected)
            # Only discard duplicate/non-selected new spectral weight files after a
            # complete selected checkpoint exists. Never delete earlier campaigns.
            for k in a.ranks:
                folder=run/f"k{k}"
                for path in [folder/"candidate-patch.pt",*folder.glob("layer-*.pt"),*folder.glob("*.tmp")]:
                    if path.is_file():path.unlink()
            local_exposures=sum(read(f)["token_exposures"] for f in run.glob("k*/layer-*.json"))
            sync_exposures=sum(r["sync_token_exposures"] for r in rank_rows)
            update("independent",selected_rank=selected["rank"],local_token_exposures=local_exposures,
                   sync_token_exposures=sync_exposures)
            confirm_cutoff=min(end-60,time.monotonic()+max(120,(end-time.monotonic())*.4))
            confirm=execute([spec("independent","confirm",run,0,("--patch",patch))],confirm_cutoff)
            update("fast50")
            env=dict(os.environ,PYTHONPATH=str(ROOT),PYTHONUNBUFFERED="1",
                     CUDA_VISIBLE_DEVICES=",".join(u for _,u in devices))
            quality=execute([("parallel-Fast50",[sys.executable,"-u",str(Path(__file__).resolve()),
                    "--quality-worker",str(config),"--output-dir",str(run)],env,cpus)],end)
            independent=read(run/"independent.json") if confirm.get("independent")==0 else None
            fast50=read(run/"fast50-comparison.json") if quality.get("parallel-Fast50")==0 else None
            summary={"selected":selected,"ranks":rank_rows,
                     "local_token_exposures":local_exposures,"sync_token_exposures":sync_exposures,
                     "sync_target_reached":sync_exposures>=a.sync_tokens,"independent":independent,
                     "fast50":fast50,"fast500":"not run","quality_preserving_speed_claim":False,
                     "two_x_achieved":False,"elapsed_seconds":time.monotonic()-started}
            write_json(run/"summary.json",summary)
            update("complete",status="completed_screening" if independent and fast50 else "partial")
            print(json.dumps(summary,indent=2),flush=True)
    except BaseException as exc:
        update(state["stage"],status="failed",error=repr(exc))
        raise


if __name__=="__main__":
    main()
