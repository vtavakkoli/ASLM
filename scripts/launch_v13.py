#!/usr/bin/env python3
"""GPU-only ASLM V0.13 quality-first campaign; one process per idle GPU."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import queue
import re
import subprocess
import sys
import threading
import time
from launch import ROOT,inventory,busy
sys.path.insert(0,str(ROOT))
from aslm.v13_protocol import CORE,QWEN_MODELS,write_json,quality_gate

ENGINES=("packed","grouped","triton","graph","int8")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--campaign",choices=("quality","optimize"),default="quality")
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--models",nargs="*",default=list(QWEN_MODELS[2:]),help="HF models; empty list runs native only")
    p.add_argument("--benchmarks",nargs="+",default=list(CORE))
    p.add_argument("--manifest");p.add_argument("--exclude-manifest");p.add_argument("--quality-run")
    p.add_argument("--engines",nargs="+",choices=ENGINES,default=list(ENGINES))
    p.add_argument("--limit",type=int,default=50);p.add_argument("--seed",type=int,default=2027)
    p.add_argument("--dtype",choices=("bfloat16","float32"),default="bfloat16")
    p.add_argument("--fewshot",type=int,default=0);p.add_argument("--max-context",type=int,default=2048)
    p.add_argument("--max-gen",type=int,default=256);p.add_argument("--tokens",type=int,default=128)
    p.add_argument("--prompt-set",choices=("screen","confirmation"),default="screen")
    p.add_argument("--repeats",type=int,default=3);p.add_argument("--threads",type=int,default=4)
    p.add_argument("--gpus",default="auto");p.add_argument("--max-workers",type=int,default=4)
    p.add_argument("--wait-seconds",type=int,default=3600);p.add_argument("--gpu-memory-limit",type=int,default=512)
    p.add_argument("--output-dir");p.add_argument("--dry-run",action="store_true")
    p.add_argument("--resume",action="store_true",help="resume a finished quality campaign, retaining valid benchmark reports")
    a=p.parse_args()
    if min(a.limit,a.threads,a.max_workers,a.tokens,a.repeats,a.max_gen,a.wait_seconds)<1 or a.max_context<=a.max_gen or a.fewshot!=0:p.error("invalid counts; initial standard screen is zero-shot")
    checkpoint=Path(a.checkpoint).resolve()
    for f in ("weights.pt","metadata.json"):
        if not (checkpoint/f).is_file():p.error(f"portable checkpoint lacks {f}")
    run=Path(a.output_dir or f"logs/aslm-v13-{a.campaign}-{datetime.now():%Y%m%d-%H%M%S}").resolve()
    source=Path(a.quality_run).resolve() if a.quality_run else None
    if a.campaign=="optimize" and source is None:p.error("--quality-run required")
    if len(set(a.models))!=len(a.models) or len(set(a.engines))!=len(a.engines):p.error("duplicate jobs")
    manifest=Path(a.manifest).resolve() if a.manifest else (source/"manifest.json" if source else run/"manifest.json")
    common=[sys.executable,"-u","-m"]
    names=["aslm-native-2b"]+[re.sub(r"[^a-zA-Z0-9._-]+","-",m).lower() for m in a.models]
    if len(set(names))!=len(names):p.error("duplicate normalized names")
    if a.campaign=="optimize":names=["reference"]+a.engines
    if a.dry_run:
        print(json.dumps({"campaign":a.campaign,"jobs":names,"manifest":str(manifest),"gpus":a.gpus,"output":str(run)},indent=2));return 0
    if a.resume:
        if a.campaign!="quality" or not a.output_dir or a.manifest or a.exclude_manifest or source:
            p.error("--resume requires an existing quality --output-dir and its original manifest")
        if not (run/"status.json").is_file() or not (run/"manifest.json").is_file():p.error("missing existing quality campaign")
        previous=json.loads((run/"status.json").read_text())
        if previous.get("campaign")!="quality" or set(previous.get("jobs",{}))!=set(names):p.error("resume the same model list")
        if any(j["status"] in ("running","queued") for j in previous["jobs"].values()):
            p.error("original campaign has active/queued jobs; wait for it to finish before resuming")
        # Require prior reports to use the same evaluation settings. The model
        # identity and manifest sample IDs are checked again by the evaluator.
        for n in names:
            q=run/(n+".json")
            if q.exists():
                proto=json.loads(q.read_text())["protocol"]
                if any(proto[k]!=v for k,v in (("dtype",a.dtype),("shots",a.fewshot),("max_context",a.max_context),("max_gen",a.max_gen))):
                    p.error("resume requires the original dtype, shots, context and generation budget")
    else:
        run.mkdir(parents=True,exist_ok=False)
    if a.campaign=="quality" and not a.manifest and not a.resume:
        with (run/"prepare.log").open("w") as f:
            cmd=common+["aslm.v13_quality","prepare","--benchmarks",*a.benchmarks,
                        "--limit",str(a.limit),"--seed",str(a.seed),"--output",str(manifest)]
            if a.exclude_manifest:cmd+=["--exclude-manifest",str(Path(a.exclude_manifest).resolve())]
            print("Preparing shared sample manifest",flush=True)
            rc=subprocess.run(cmd,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT).returncode
        if rc:raise SystemExit("Manifest preparation failed; see prepare.log")
    if not manifest.is_file():p.error("missing manifest")
    if manifest!=run/"manifest.json":
        (run/"manifest.json").write_text(manifest.read_text())
    manifest=run/"manifest.json"
    if a.campaign=="optimize":
        reference=source/"aslm-native-2b.json";qr=json.loads(reference.read_text())
        if qr.get("status")!="completed" or qr.get("engine")!="reference":p.error("complete native reference quality result required")
        if qr.get("manifest_id")!=json.loads(manifest.read_text()).get("manifest_id"):p.error("manifest mismatch")
        if qr["protocol"]["dtype"]!=a.dtype:p.error("dtype must match quality run")
        a.fewshot=qr["protocol"]["shots"];a.max_context=qr["protocol"]["max_context"];a.max_gen=qr["protocol"]["max_gen"]
    cards=sorted(inventory(),key=lambda x:(x[2]>a.gpu_memory_limit or x[3]>5,x[2],x[0]));visible=os.environ.get("CUDA_VISIBLE_DEVICES")
    permitted=set(visible.split(",")) if visible is not None else None
    requested=None if a.gpus=="auto" else set(a.gpus.split(","))
    allowed=[(i,u) for i,u,_,_ in cards if (permitted is None or str(i) in permitted or u in permitted)
             and (requested is None or str(i) in requested)]
    if not allowed:p.error("no allowed physical GPU")
    print("Permitted physical GPUs:",[i for i,_ in allowed],flush=True)
    start=time.monotonic();state={n:{"status":"queued"} for n in names};mutex=threading.Lock()
    def update(name=None,**kw):
        with mutex:
            if name is not None:state[name].update(kw)
            write_json(run/"status.json",{"campaign":a.campaign,"total":len(state),
                "finished":sum(j["status"] in ("passed","failed","quality_rejected","blocked") for j in state.values()),
                "elapsed_seconds":time.monotonic()-start,"jobs":state})
            if name is not None:print(name,state[name],flush=True)
    update()
    def quality_cmd(src,engine,out):
        cmd=common+["aslm.v13_quality","evaluate",*src,"--manifest",str(manifest),"--output",str(out),
            "--device","cuda:0","--dtype",a.dtype,"--fewshot",str(a.fewshot),"--max-context",str(a.max_context),
            "--max-gen",str(a.max_gen),"--threads",str(a.threads),"--engine",engine]
        if a.resume and out.is_file():cmd+=["--resume"]
        return cmd
    def speed_cmd(engine,out,quality=None,baseline=None):
        cmd=common+["aslm.v13_speed","--checkpoint",str(checkpoint),"--quality-report",str(reference),
                    "--output",str(out),"--engine",engine,"--device","cuda:0","--dtype",a.dtype,
                    "--tokens",str(a.tokens),"--repeats",str(a.repeats),"--threads",str(a.threads),"--seed",str(a.seed),"--prompt-set",a.prompt_set]
        if engine=="reference":cmd+=["--profile"]
        else:cmd+=["--candidate-quality-report",str(quality),"--reference-speed-report",str(baseline)]
        return cmd
    def execute(name,phase,cmd,card):
        i,u=card;log=run/f"{name}-{phase}.log"
        update(name,status="running",phase=phase,gpu=i,log=log.name)
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=u,PYTHONUNBUFFERED="1",TOKENIZERS_PARALLELISM="false")
        with log.open("a" if a.resume else "w") as f:
            if a.resume:f.write("\n--- resumed quality campaign ---\n");f.flush()
            proc=subprocess.run(cmd,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT)
        return proc.returncode
    work=queue.Queue()
    if a.campaign=="quality":
        for name,src in zip(names,[["--checkpoint",str(checkpoint)]]+[["--model",m] for m in a.models]):work.put((name,src))
    else:work.put(("optimize-all",None))
    def process(card,item):
        name,src=item
        if a.campaign=="quality":
            rc=execute(name,"quality",quality_cmd(src,"reference",run/(name+".json")),card)
            update(name,status="passed" if rc==0 else "failed",exit_code=rc)
            return
        base=run/"reference-speed.json"
        rc=execute("reference","speed",speed_cmd("reference",base),card)
        update("reference",status="passed" if rc==0 else "failed",exit_code=rc)
        if rc:
            for e in a.engines:update(e,status="blocked",reason="reference speed failed")
            return
        for e in a.engines:
            q=run/(e+"-quality.json");out=run/(e+"-speed.json")
            rc=execute(e,"quality",quality_cmd(["--checkpoint",str(checkpoint)],e,q),card)
            if rc:
                update(e,status="failed",exit_code=rc);continue
            gate=quality_gate(qr,json.loads(q.read_text()))
            if not gate["passed"]:
                write_json(out,{"status":"quality_rejected","engine":e,"quality_gate":gate})
                update(e,status="quality_rejected",reason_count=len(gate["reasons"]));continue
            rc=execute(e,"speed",speed_cmd(e,out,q,base),card)
            update(e,status="passed" if rc==0 else "failed",exit_code=rc)
    def worker(card):
        i,u=card;locks=Path.home()/".cache"/"aslm-gpu-locks";locks.mkdir(parents=True,exist_ok=True)
        deadline=time.monotonic()+a.wait_seconds
        with (locks/(u+".lock")).open("a") as lock:
            while not work.empty() and time.monotonic()<deadline:
                try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:time.sleep(5);continue
                try:
                    if busy(u,a.gpu_memory_limit):time.sleep(5);continue
                    try:item=work.get_nowait()
                    except queue.Empty:return
                    try:process(card,item)
                    except Exception as exc:
                        print(f"Worker failed: {type(exc).__name__}: {exc}",flush=True)
                        for n in ([item[0]] if a.campaign=="quality" else names):
                            if state[n]["status"] in ("queued","running"):update(n,status="failed",error=str(exc)[:500])
                    finally:work.task_done()
                    deadline=time.monotonic()+a.wait_seconds
                finally:fcntl.flock(lock,fcntl.LOCK_UN)
    # Optimization sequence is on one physical GPU (first idle card wins).
    with ThreadPoolExecutor(max_workers=min(len(allowed),a.max_workers)) as pool:
        list(pool.map(worker,allowed))
    for n,j in state.items():
        if j["status"]=="queued":update(n,status="blocked",reason="no idle GPU before timeout")
    print("Results:",run,flush=True)
    return int(any(j["status"]!="passed" for j in state.values()))

if __name__=="__main__":raise SystemExit(main())
