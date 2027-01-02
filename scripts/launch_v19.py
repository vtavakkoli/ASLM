"""Run full-size GPU smoke before a larger V19 campaign; explicitly allocated GPUs only."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,required=True,help="number of already allocated visible GPUs")
    p.add_argument("--prepare-workers",type=int,default=None)
    p.add_argument("--smoke-only",action="store_true")
    p.add_argument("campaign",nargs=argparse.REMAINDER)
    a=p.parse_args()
    import torch
    visible=torch.cuda.device_count()
    prep=a.prepare_workers or a.workers
    if not 1<=prep<=a.workers<=min(8,visible):p.error("workers must fit explicitly available visible devices (1–8)")
    mask=os.environ.get("CUDA_VISIBLE_DEVICES")
    devices=mask.split(",") if mask else [str(i) for i in range(visible)]
    extra=a.campaign[1:] if a.campaign and a.campaign[0]=="--" else a.campaign
    if any(x=="--phase" or x.startswith("--phase=") or x=="--output" or x.startswith("--output=")
           or x=="--smoke" or x.startswith("--teacher-cache") for x in extra):p.error("launcher controls phase/output/smoke/cache")
    root=a.output;root.mkdir(parents=True,exist_ok=False)
    status={"status":"running","workers":a.workers,"prepare_workers":prep,"phases":{}}
    start=time.monotonic()
    def persist():
        status["elapsed_seconds"]=time.monotonic()-start
        tmp=root/"status.tmp";tmp.write_text(json.dumps(status,indent=2));tmp.replace(root/"status.json")
    def phase(stage,out,workers,smoke=False):
        name=out.name+"-"+stage;status["phases"][name]="running";persist()
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=",".join(devices[:workers]),PYTHONUNBUFFERED="1",
                 TOKENIZERS_PARALLELISM="false",OMP_NUM_THREADS="2")
        cmd=[sys.executable,"-u","-m","aslm.v19_campaign"] if workers==1 else [
            sys.executable,"-m","torch.distributed.run","--standalone",f"--nproc-per-node={workers}","--module","aslm.v19_campaign"]
        cmd+=["--phase",stage,"--output",str(out),*extra]
        if smoke:cmd+=["--smoke"]
        print("START",name,flush=True)
        with (root/(name+".log")).open("w") as log:
            proc=subprocess.Popen(cmd,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
            try:
                for line in proc.stdout:
                    print(line,end="",flush=True);log.write(line);log.flush()
                rc=proc.wait()
            except BaseException:
                proc.terminate();proc.wait();raise
        status["phases"][name]="passed" if rc==0 else "failed";persist()
        if rc:raise subprocess.CalledProcessError(rc,cmd)
        print("END",name,flush=True)
    def run(out,smoke):
        phase("prepare",out,prep,smoke);phase("train",out,a.workers,smoke);phase("evaluate",out,1,smoke)
        r=json.loads((out/"results.json").read_text())
        if smoke:
            t=json.loads((out/"training.json").read_text())
            if r["status"]!="completed" or t["steps"]!=3:raise RuntimeError("full-size GPU smoke did not pass")
        return r["status"]
    persist()
    try:
        smoke=root/"smoke";run(smoke,True)
        # Only retire heavy artifacts in the just-created successful smoke.
        for name in ("student.pt","windows.pt","embedding-init.pt"):(smoke/name).unlink(missing_ok=True)
        shutil.rmtree(smoke/"targets",ignore_errors=True)
        shutil.rmtree(smoke/"layer-init",ignore_errors=True)
        status["status"]="smoke_only" if a.smoke_only else run(root/"native-1.787b",False)
    except BaseException as exc:
        status["status"]="failed";status["error"]=repr(exc);raise
    finally:persist()


if __name__=="__main__":main()
