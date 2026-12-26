#!/usr/bin/env python3
"""Run matched ASLM experiments on idle, visible GPUs, one worker per card."""
import argparse
import concurrent.futures
import csv
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import time
import threading
import shlex

ROOT = Path(__file__).resolve().parents[1]


def query(fields, kind="gpu"):
    result = subprocess.run(["nvidia-smi", f"--query-{kind}={fields}",
                             "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True)
    return [[s.strip() for s in r] for r in csv.reader(result.stdout.splitlines()) if r]


def inventory():
    return [(int(i), uuid, float(used), float(util))
            for i, uuid, used, util in query("index,uuid,memory.used,utilization.gpu")]


def busy(uuid, memory_limit):
    active = {r[0] for r in query("gpu_uuid", "compute-apps")}
    return uuid in active or any(u == uuid and (m > memory_limit or util > 5)
                                 for _, u, m, util in inventory())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True)
    p.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    p.add_argument("--variants", nargs="+", choices=("dense","spectral","adaptive","native","progressive"), default=["dense","spectral","adaptive","native","progressive"])
    p.add_argument("--gpus", default="auto", help="physical indices, comma-separated, intersected with CUDA_VISIBLE_DEVICES")
    p.add_argument("--seeds", nargs="+", type=int, default=[42])
    p.add_argument("--preset", choices=("tiny","small","medium","large"))
    p.add_argument("--steps", type=int)
    p.add_argument("--context", type=int)
    p.add_argument("--batch-size", type=int)
    p.add_argument("--prompts", type=int)
    p.add_argument("--windows", type=int, default=50)
    p.add_argument("--width", type=int, default=4)
    p.add_argument("--tile", type=int, default=8)
    p.add_argument("--k", type=int, default=16)
    p.add_argument("--max-k", type=int, default=32)
    p.add_argument("--epsilon", type=float, default=.1)
    p.add_argument("--backend", choices=("auto","coo","csr","triton"), default="auto")
    p.add_argument("--gpu-memory-limit", type=float, default=512)
    p.add_argument("--wait-seconds", type=int, default=900)
    p.add_argument("--output-dir")
    a = p.parse_args()
    smoke = a.mode == "smoke"
    preset = a.preset or ("tiny" if smoke else "small")
    steps = a.steps if a.steps is not None else (50 if smoke else 5000)
    context = a.context if a.context is not None else (64 if smoke else 256)
    batch = a.batch_size if a.batch_size is not None else (4 if smoke else 8)
    prompts = a.prompts if a.prompts is not None else (5 if smoke else 50)
    if min(steps, context-1, batch, prompts, a.windows, a.width) < 1:
        p.error("positive counts and context >= 2 required")
    data = str(Path(a.data).resolve())
    if not (Path(data)/"meta.json").exists():
        p.error("prepare the corpus first with python -m aslm.data")
    run = Path(a.output_dir or f"logs/aslm-{a.mode}-{datetime.now():%Y%m%d-%H%M%S}").resolve()
    run.mkdir(parents=True, exist_ok=False)
    cards = inventory()
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    permitted = set(visible.split(",")) if visible is not None else None
    requested = None if a.gpus == "auto" else set(a.gpus.split(","))
    allowed = [(i,u) for i,u,_,_ in cards
               if (permitted is None or str(i) in permitted or u in permitted)
               and (requested is None or str(i) in requested)]
    if not allowed:
        raise SystemExit("No requested GPUs within CUDA_VISIBLE_DEVICES")
    print("Permitted physical GPUs:", [i for i,_ in allowed], flush=True)
    tasks = queue.Queue()
    names = [(v,s) for s in a.seeds for v in a.variants]
    for item in names:
        tasks.put(item)
    state = {f"{v}-{s}": {"status":"queued"} for v,s in names}
    guard = threading.Lock()
    started = time.monotonic()

    def update(name, **values):
        with guard:
            state[name].update(values)
            report = {"jobs": state, "total": len(state),
                      "finished": sum(x["status"] in ("passed","failed") for x in state.values()),
                      "elapsed_seconds": time.monotonic()-started}
            tmp = run/"status.tmp"
            tmp.write_text(json.dumps(report, indent=2))
            tmp.replace(run/"status.json")
            print(name, state[name], flush=True)

    def worker(card):
        index, uuid = card
        # Cooperative lock across multiple ASLM launchers using the same account/node.
        path = Path.home()/".cache"/"aslm-gpu-locks"
        path.mkdir(parents=True, exist_ok=True)
        with (path / (uuid+".lock")).open("w") as lock:
            deadline = time.monotonic()+a.wait_seconds
            while not tasks.empty() and time.monotonic() <= deadline:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    time.sleep(5)
                    continue
                try:
                    if busy(uuid, a.gpu_memory_limit):
                        time.sleep(5)
                        continue
                    try:
                        variant, seed = tasks.get_nowait()
                    except queue.Empty:
                        break
                    name = f"{variant}-{seed}"
                    checkpoint = run/(name+".pt")
                    update(name, status="running", gpu=index)
                    env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid, PYTHONUNBUFFERED="1")
                    common = [sys.executable, "-u", "-m"]
                    train = common + ["aslm.train", "--data", data, "--device","cuda:0",
                        "--variant",variant,"--preset",preset,"--steps",str(steps),
                        "--context",str(context),"--batch-size",str(batch),"--seed",str(seed),
                        "--tile",str(a.tile),"--k",str(a.k),"--max-k",str(a.max_k),
                        "--horizon",str(a.width), "--eval-every",str(min(steps,100)), "--output",str(checkpoint)]
                    # Separate full tier and progressive runs on the same weights.
                    phases = [("train", train)]
                    for suffix, eps in ([("full",None), ("progressive",a.epsilon)] if variant=="progressive" else [("eval",None)]):
                        cmd = common + ["aslm.evaluate","--checkpoint",str(checkpoint),
                            "--data",data,"--device","cuda:0","--windows",str(a.windows),
                            "--prompts",str(prompts),"--tokens",str(min(32 if smoke else 128,context//2)),
                            "--width",str(a.width),"--backend",a.backend,
                            "--output",str(run/(name+"-"+suffix+".json"))]
                        if eps is not None:
                            cmd += ["--epsilon",str(eps)]
                        phases.append((suffix,cmd))
                    rc = -1
                    try:
                        for phase, cmd in phases:
                            # Recheck after each process has exited; avoid competing allocations.
                            for attempt in range(12):
                                if not busy(uuid,a.gpu_memory_limit):
                                    break
                                time.sleep(5)
                            else:
                                rc = 75
                                break
                            log = run/(name+"-"+phase+".log")
                            update(name, status="running", phase=phase, log=str(log))
                            with log.open("w") as f:
                                f.write(shlex.join(cmd)+"\n")
                                f.flush()
                                rc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
                            if rc != 0:
                                break
                        update(name, status="passed" if rc==0 else "failed", exit_code=rc)
                    except Exception as exc:
                        update(name, status="failed", error=str(exc))
                    finally:
                        tasks.task_done()
                    deadline = time.monotonic()+a.wait_seconds
                finally:
                    fcntl.flock(lock, fcntl.LOCK_UN)
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(allowed)) as pool:
        list(pool.map(worker, allowed))
    for name in state:
        if state[name]["status"] == "queued":
            update(name, status="failed", error="no idle GPU before timeout")
    print("Results:", run, flush=True)
    if any(v["status"]!="passed" for v in state.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
