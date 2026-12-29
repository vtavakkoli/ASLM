#!/usr/bin/env python3
"""Resume an existing, saved V15 Fast500 run across all idle permitted GPUs.

With --takeover, stop ONLY that run's legacy evaluator at a persisted benchmark
boundary. All completed rows are validated and reused; the current uncommitted
benchmark, if any, is the only work that can be lost. Never restart training.
"""
import argparse
from contextlib import ExitStack
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import sys
import time
from types import SimpleNamespace

from launch import inventory,busy

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from aslm.v13_protocol import CORE,write_json,retained_quality_rows
from aslm.v13_tasks import validate_manifest
from aslm.v15_parallel import GPUWorkers,proxy_adapter,cpu_layout


def read(path):
    return json.loads(Path(path).read_text())


def sha256_file(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b""):h.update(chunk)
    return h.hexdigest()


def legacy_pids(run):
    """Match own-user exact module and exact output directory, never pkill."""
    found=[]
    for p in Path("/proc").iterdir():
        if not p.name.isdigit():continue
        try:
            if p.stat().st_uid!=os.getuid():continue
            args=[a.decode(errors="surrogateescape") for a in (p/"cmdline").read_bytes().split(b"\0") if a]
            if "-m" not in args or args[args.index("-m")+1]!="aslm.v15_campaign":continue
            if "--output" not in args:continue
            output=Path(args[args.index("--output")+1])
            if not output.is_absolute():output=(p/"cwd").resolve()/output
            if output.resolve()==run.resolve():found.append(int(p.name))
        except (OSError,ValueError,IndexError):continue
    return sorted(found)


def completed_rows(run):
    results=set()
    for role in ("teacher","candidate"):
        p=run/f"{role}-fast500.json"
        if p.exists():
            d=read(p)
            results.update((role,k) for k,v in d.get("benchmarks",{}).items() if v.get("status")=="completed")
    return results


def stop_at_boundary(run,wait,allow):
    pids=legacy_pids(run)
    if not pids:return
    if len(pids)!=1:raise RuntimeError("more than one matching V15 process; refusing takeover")
    if not allow:raise RuntimeError("legacy V15 job is active; use --takeover for a verified handoff")
    pid=pids[0]
    state=read(run/"status.json")
    if state.get("stage")!="fast500" or state.get("stages",{}).get("save",{}).get("status")!="passed":
        raise RuntimeError("legacy job is not at saved-checkpoint Fast500; refusing to stop it")
    before=completed_rows(run)
    print(f"Waiting for legacy PID {pid} to persist its current benchmark (up to {wait}s)",flush=True)
    deadline=time.monotonic()+wait
    # Zero is an explicit opt-in to immediate restart of the uncommitted task.
    while wait>0 and completed_rows(run)==before:
        if pid not in legacy_pids(run):return
        if time.monotonic()>=deadline:
            raise TimeoutError("no checkpoint boundary yet; original evaluation left running. Retry with a longer --handoff-wait or use 0 to restart the unfinished benchmark")
        time.sleep(2)
    if pid in legacy_pids(run):
        # Recheck the PID and command line immediately before signaling. A
        # pidfd, where available, eliminates PID reuse between check and signal.
        if hasattr(os,"pidfd_open") and hasattr(signal,"pidfd_send_signal"):
            try:fd=os.pidfd_open(pid)
            except ProcessLookupError:return
            try:
                if pid in legacy_pids(run):signal.pidfd_send_signal(fd,signal.SIGTERM)
            finally:os.close(fd)
        else:
            if pid in legacy_pids(run):
                try:os.kill(pid,signal.SIGTERM)
                except ProcessLookupError:return
        deadline=time.monotonic()+60
        while pid in legacy_pids(run):
            if time.monotonic()>=deadline:raise RuntimeError("legacy process did not exit; no force kill attempted")
            time.sleep(1)
    print("Legacy evaluator released; saved model and benchmark data preserved.",flush=True)


def permitted_devices(gpus):
    visible=os.getenv("CUDA_VISIBLE_DEVICES")
    permitted=set(visible.split(",")) if visible is not None else None
    requested=None if gpus=="auto" else set(gpus.split(","))
    rows=inventory()
    return [(i,u) for i,u,_,_ in rows
            if (permitted is None or str(i) in permitted or u in permitted)
            and (requested is None or str(i) in requested or u in requested)]


def reserve_devices(stack,gpus,memory_limit,wait,limit):
    allowed=permitted_devices(gpus)
    if not allowed:raise RuntimeError("no requested GPUs within CUDA_VISIBLE_DEVICES")
    root=Path.home()/".cache"/"aslm-gpu-locks";root.mkdir(parents=True,exist_ok=True)
    deadline=time.monotonic()+wait
    while True:
        devices=[]
        for i,u in allowed:
            if len(devices)>=limit:break
            lock=(root/(u+".lock")).open("a")
            try:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                lock.close();continue
            if busy(u,memory_limit):
                lock.close();continue
            stack.enter_context(lock)
            devices.append((i,u))
        if devices:return devices
        if time.monotonic()>=deadline:raise RuntimeError("no idle permitted GPU")
        print("Waiting for idle GPUs...",flush=True);time.sleep(10)


def old_report_identity(report,meta,summary,role,manifest,protocol,patch_sha):
    expected=summary[f"{role}_parameters"]
    if report.get("model")!=meta["model"] or report.get("revision")!=meta["revision"]:
        raise RuntimeError(f"{role}: saved report model/revision mismatch")
    if report.get("transformers")!=meta["transformers"] or report.get("parameters")!=expected:
        raise RuntimeError(f"{role}: saved report implementation/parameter mismatch")
    if report.get("manifest_id")!=manifest["manifest_id"] or report.get("protocol")!=protocol:
        raise RuntimeError(f"{role}: saved report protocol/manifest mismatch")
    old_sha=report.get("parallel",{}).get("candidate_patch_sha256")
    if role=="candidate" and old_sha is not None and old_sha!=patch_sha:
        raise RuntimeError("candidate checkpoint changed since prior parallel run")


def finalize(run,status,summary,teacher,candidate,manifest,fast50,tolerance,ppl_ratio,info):
    from aslm.v14_campaign import compare_quality,relative_gate
    if teacher.get("status")!="completed" or candidate.get("status")!="completed":
        raise RuntimeError("Fast500 incomplete; resume without discarding completed rows")
    if set(teacher["benchmarks"])!=set(CORE) or set(candidate["benchmarks"])!=set(CORE):
        raise RuntimeError("Fast500 benchmark coverage mismatch")
    for role,d in (("teacher",teacher),("candidate",candidate)):
        # Revalidate every sample and per-example leaf before publishing totals.
        if set(retained_quality_rows(d,d,manifest))!=set(CORE):
            raise RuntimeError(f"{role}: incomplete per-example Fast500 coverage")
    comp=compare_quality(teacher,candidate,tolerance)
    comp["disjoint_from_fast50"]=manifest.get("excluded_manifest_id")==fast50.get("manifest_id")
    summary["quality"]["fast500"]=comp
    eligible=(summary["compressed_layers"]>0 and summary["candidate_cache"]["passed"]
              and relative_gate(summary["teacher_lm"],summary["candidate_lm"],ppl_ratio)
              and summary["teacher_speed"]["repeat_stable"] and summary["candidate_speed"]["repeat_stable"]
              and all(summary["quality"].get(f"fast{n}",{}).get("passed",False) for n in (50,500))
              and comp["disjoint_from_fast50"] and summary["speedup"]>1.)
    summary["quality_preserving_speed_claim"]=bool(eligible)
    summary["two_x_achieved"]=bool(eligible and summary["speedup"]>=2.)
    summary["fast500_parallel_evaluation"]=info
    status["stage"]="fast500"
    status["stages"]["fast500"]={"status":"passed" if comp["passed"] else "rejected","parallel":True}
    status["status"]="completed" if eligible else "completed_not_qualified"
    status.pop("error",None)
    write_json(run/"summary.json",summary)
    write_json(run/"status.json",status)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--gpus",default="auto")
    p.add_argument("--takeover",action="store_true",help="stop matching legacy evaluator after persisted benchmark")
    p.add_argument("--handoff-wait",type=int,default=900,help="0 opts into restarting the in-flight benchmark immediately")
    p.add_argument("--wait-seconds",type=int,default=180)
    p.add_argument("--gpu-memory-limit",type=float,default=512)
    p.add_argument("--torch-threads-per-gpu",type=int,default=4,help="0 uses all cores assigned to each worker; 4 avoids GPU-inference CPU oversubscription")
    p.add_argument("--generation-chunk",type=int,default=1)
    p.add_argument("--max-ppl-ratio",type=float,default=1.05,help="same threshold as original V15 campaign")
    a=p.parse_args()
    if min(a.handoff_wait,a.wait_seconds,a.torch_threads_per_gpu)<0 or a.generation_chunk<1 or a.max_ppl_ratio<1:
        p.error("invalid settings")
    run=a.run.resolve()
    status=read(run/"status.json");summary=read(run/"summary.json")
    patch=run/"candidate-patch.pt"
    manifest_path=run/"fast500-manifest.json"
    manifest=read(manifest_path);fast50=read(run/"fast50-manifest.json")
    validate_manifest(manifest);validate_manifest(fast50)
    if (set(manifest["benchmarks"])!=set(CORE) or not all(v["status"]=="ready" for v in manifest["benchmarks"].values())
        or manifest.get("excluded_manifest_id")!=fast50.get("manifest_id")):
        raise RuntimeError("cannot validate disjoint Fast50/Fast500 manifests")
    if status["stages"]["save"]["status"]!="passed" or not patch.is_file():
        raise RuntimeError("saved V15 checkpoint required")
    meta=status["teacher"]
    # Fingerprint exact saved weights; V15 metadata pins immutable HF revision.
    if not meta.get("revision") or len(meta["revision"])!=40:raise RuntimeError("unpinned teacher revision")
    if patch.stat().st_size!=status["stages"]["save"]["bytes"]:raise RuntimeError("saved patch size mismatch")
    patch_sha=sha256_file(patch)
    role_paths={r:run/f"{r}-fast500.json" for r in ("teacher","candidate")}
    config=read(role_paths["teacher"]) if role_paths["teacher"].exists() else read(run/"teacher-fast50.json")
    protocol={**config["protocol"],"seed":manifest["seed"],"limit_per_benchmark":manifest["limit_per_benchmark"]}
    if protocol["shots"]!=0 or protocol["dtype"]!=meta["dtype"].removeprefix("torch."):
        raise RuntimeError("unsupported original evaluation settings")
    tolerance=summary["quality"]["fast50"]["tolerance_absolute"]
    from aslm.v13_tasks import check_harness
    check_harness()
    cpus=sorted(os.sched_getaffinity(0)) if hasattr(os,"sched_getaffinity") else list(range(os.cpu_count() or 1))
    output=run/"fast500-parallel";output.mkdir(exist_ok=True)
    started=time.monotonic()
    with (output/"resume.lock").open("a") as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError("another parallel evaluator owns this run")
        if not permitted_devices(a.gpus):raise RuntimeError("no permitted GPUs; legacy evaluation unchanged")
        if status["status"] in ("completed","completed_not_qualified") and all(p.exists() and read(p).get("status")=="completed" for p in role_paths.values()):
            print("Original Fast500 already completed; nothing to resume.",flush=True);return 0
        # Before interrupting a legacy job, validate every existing report.
        for role,path in role_paths.items():
            if path.exists():old_report_identity(read(path),meta,summary,role,manifest,protocol,patch_sha)
        stop_at_boundary(run,a.handoff_wait,a.takeover)
        status=read(run/"status.json");summary=read(run/"summary.json")
        # If the legacy process completed just before handoff, avoid duplicate work.
        if status["status"] in ("completed","completed_not_qualified") and all(p.exists() and read(p).get("status")=="completed" for p in role_paths.values()):
            print("Original Fast500 completed during handoff.",flush=True);return 0
        for role,path in role_paths.items():
            if path.exists():
                old_report_identity(read(path),meta,summary,role,manifest,protocol,patch_sha)
                backup=output/f"original-{role}-fast500.json"
                if not backup.exists():shutil.copy2(path,backup)
        with ExitStack() as stack:
            devices=reserve_devices(stack,a.gpus,a.gpu_memory_limit,a.wait_seconds,len(cpus))
            parent,shards=cpu_layout(cpus,len(devices))
            info={"requested_gpus":a.gpus,"workers":len(devices),"allocated_cpu_threads":len(cpus),
                  "parent_cpu_threads":len(parent),"worker_cpu_threads":[len(s) for s in shards],
                  "candidate_patch_sha256":patch_sha,"wall_seconds":0.,
                  "protocol":"exact same per-request, batch-one reference adapter; original harness aggregates scores",
                  "roles":{}}
            print(f"Reserved GPUs {[i for i,_ in devices]} | {len(cpus)} permitted CPU threads",flush=True)
            print(f"Reusing {len(completed_rows(run))} completed benchmark rows",flush=True)
            write_json(output/"status.json",{"status":"running",**info})
            if hasattr(os,"sched_setaffinity"):os.sched_setaffinity(0,set(parent))
            try:
                from transformers import AutoTokenizer
                from aslm.v13_quality import evaluate
                tok=AutoTokenizer.from_pretrained(meta["model"],revision=meta["revision"],trust_remote_code=False)
                for role,path in role_paths.items():
                    t0=time.monotonic()
                    identity={**meta,"parameters":summary[f"{role}_parameters"]}
                    previous=read(path) if path.exists() else None
                    if previous is not None and previous.get("status")=="completed" and set(retained_quality_rows(previous,previous,manifest))==set(CORE):
                        info["roles"][role]={"status":"reused","seconds":0.}
                        print(f"{role}: all Fast500 results already complete; reusing.",flush=True)
                        continue
                    print(f"START {role}: resume with {len(devices)} GPUs",flush=True)
                    with GPUWorkers(devices,cpus,a.torch_threads_per_gpu,meta,role,patch,
                                    protocol["max_context"],protocol["max_gen"],generation_chunk=a.generation_chunk) as pool:
                        gpu={"name":pool.info[0]["gpu"]}
                        if pool.info[0]["parameters"]!=identity["parameters"]:
                            raise RuntimeError("worker parameter count differs from saved V15 checkpoint")
                        if previous is not None and previous.get("gpu")!=gpu:
                            raise RuntimeError("worker GPU model differs from saved benchmark")
                        if gpu["name"]!=meta["gpu"]:raise RuntimeError("GPU class differs from original V15 run")
                        proxy=proxy_adapter(pool,tok,protocol["max_context"],protocol["max_gen"])
                        args=SimpleNamespace(manifest=str(manifest_path),output=str(path),threads=len(parent),
                            dtype=protocol["dtype"],device="cpu",engine="reference",model=meta["model"],
                            checkpoint=None,resume=path.exists(),fewshot=0,
                            max_context=protocol["max_context"],max_gen=protocol["max_gen"])
                        rc=evaluate(args,loaded=(None,tok,identity),adapter_override=proxy,
                                    gpu_override=gpu,parallel_meta={**info,"role":role})
                        if rc:raise RuntimeError(f"{role}: partial evaluation; rerun the same resume command")
                    info["roles"][role]={"status":"completed","seconds":time.monotonic()-t0}
                    write_json(output/"status.json",{"status":"running",**info})
                info["wall_seconds"]=time.monotonic()-started
                finalize(run,status,summary,read(role_paths["teacher"]),read(role_paths["candidate"]),
                         manifest,fast50,tolerance,a.max_ppl_ratio,info)
                write_json(output/"status.json",{"status":"completed",**info})
                print(f"Fast500 finished; see {run/'summary.json'}",flush=True)
            except BaseException as exc:
                write_json(output/"status.json",{"status":"failed","error":repr(exc),**info})
                raise
            finally:
                if hasattr(os,"sched_setaffinity"):os.sched_setaffinity(0,set(cpus))
    return 0


if __name__=="__main__":raise SystemExit(main())
