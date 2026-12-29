"""Request-parallel Fast-500 with one exact reference model per reserved GPU.

Only independent evaluator requests are distributed. The original harness owns
all task aggregation (including IFEval's instance-level metrics); no averaging
of independently scored shards, changes to generation caps, or batch-padding.
"""
from collections import defaultdict
import math
import multiprocessing as mp
import os
from pathlib import Path
import queue
import time
from types import SimpleNamespace
import traceback


def cpu_layout(cpus, workers):
    """Use only the scheduler's CPU affinity; give every worker a disjoint set."""
    cpus=sorted(set(cpus))
    if workers<1 or len(cpus)<workers:
        raise ValueError("at least one permitted CPU per worker is required")
    # Keep a small CPU allocation for the single harness/aggregation process.
    nparent=min(8,max(0,len(cpus)-workers),max(1,len(cpus)//(workers+1))) if len(cpus)>workers else 0
    parent=cpus[:nparent]
    rest=cpus[nparent:]
    shards=[rest[i::workers] for i in range(workers)]
    return parent or cpus[:1],shards


def work_chunks(method,args,nworkers,generation_chunk=1):
    """Preserve all likelihood choices with identical context in one worker."""
    if nworkers<1 or generation_chunk<1:raise ValueError("invalid worker count/chunk")
    if method=="loglikelihood":
        groups=defaultdict(list)
        for i,a in enumerate(args):
            groups[a[0]].append((i,a))
        groups=list(groups.values())
        size=max(1,min(16,math.ceil(len(groups)/(nworkers*8))))
        return [sum(groups[i:i+size],[]) for i in range(0,len(groups),size)]
    if method not in ("generate_until","loglikelihood_rolling"):raise ValueError("unexpected method")
    size=generation_chunk if method=="generate_until" else 1
    return [list(enumerate(args[i:i+size],start=i)) for i in range(0,len(args),size)]


def restore_reply(results,indexes,values,seen):
    if len(indexes)!=len(values):raise RuntimeError("incorrect worker result count")
    for i,value in zip(indexes,values):
        if not 0<=i<len(results) or i in seen:raise RuntimeError("duplicate or invalid worker result index")
        seen.add(i);results[i]=value


def _worker(wid,uuid,cpus,threads,meta,role,patch,max_context,max_gen,jobs,replies):
    try:
        # This process is spawned, not forked from an initialized CUDA process.
        os.environ["CUDA_VISIBLE_DEVICES"]=uuid
        os.environ["OMP_NUM_THREADS"]=str(threads)
        os.environ["MKL_NUM_THREADS"]=str(threads)
        os.environ["RAYON_NUM_THREADS"]=str(len(cpus))
        os.environ["TOKENIZERS_PARALLELISM"]="true"
        if hasattr(os,"sched_setaffinity"):os.sched_setaffinity(0,set(cpus))
        import torch
        import transformers
        from transformers import AutoModelForCausalLM,AutoTokenizer
        from .v13_quality import make_adapter
        from .v15_campaign import load_patch,set_precision
        if transformers.__version__!=meta["transformers"]:
            raise RuntimeError("Transformers version differs from original V15 run")
        torch.set_num_threads(threads)
        torch.set_num_interop_threads(1)
        set_precision()
        device="cuda:0"
        dtype=getattr(torch,meta["dtype"].removeprefix("torch."))
        tok=AutoTokenizer.from_pretrained(meta["model"],revision=meta["revision"],trust_remote_code=False)
        model=AutoModelForCausalLM.from_pretrained(meta["model"],revision=meta["revision"],
                  dtype=dtype,trust_remote_code=False).to(device).eval()
        if role=="candidate":
            # Use precisely the backends selected and saved in the V15 campaign.
            load_patch(model,patch,meta["revision"],enable_triton=True)
        model.requires_grad_(False)
        model.eval()
        params=sum(p.numel() for p in model.parameters())
        adapter=make_adapter(model,tok,device,max_context,max_gen)
        # Compare replicas on the same small fixed probes before evaluating
        # any benchmark. This also exercises the saved candidate kernels.
        probe=adapter.generate_until([SimpleNamespace(args=("The capital of Austria is",{"max_gen_toks":8,"until":[]}))])
        scores=adapter.loglikelihood([SimpleNamespace(args=("The capital of Austria is",x)) for x in (" Vienna"," Graz")])
        adapter.truncated=0;adapter.requests=0
        replies.put(("ready",wid,{"gpu":torch.cuda.get_device_name(0),"parameters":params,
                                 "cpu_count":len(cpus),"threads":threads,"probe":probe,"scores":scores}))
        while True:
            job=jobs.get()
            if job is None:return
            jobid,method,items=job
            before=adapter.truncated
            try:
                # The worker uses the unchanged single-example V13 adapter.
                # Preserve raw request arguments and original indexing.
                reqs=[SimpleNamespace(args=a) for _,a in items]
                from contextlib import redirect_stdout,redirect_stderr
                import io
                with redirect_stdout(io.StringIO()),redirect_stderr(io.StringIO()):
                    values=getattr(adapter,method)(reqs)
                replies.put(("result",wid,jobid,[i for i,_ in items],list(values),
                             adapter.truncated-before))
            except BaseException:
                replies.put(("error",wid,traceback.format_exc()[-8000:]))
                return
    except BaseException:
        replies.put(("error",wid,traceback.format_exc()[-8000:]))


class GPUWorkers:
    def __init__(self,devices,cpus,threads,meta,role,patch,max_context,max_gen,*,generation_chunk=1):
        self.devices=devices;self.generation_chunk=generation_chunk
        self.ctx=mp.get_context("spawn")
        self.jobs=self.ctx.Queue();self.replies=self.ctx.Queue()
        self.processes=[];self.info=[];self.truncated=0;self.healthy=True
        _,shards=cpu_layout(cpus,len(devices))
        try:
            for wid,((_,uuid),cores) in enumerate(zip(devices,shards)):
                nthreads=min(len(cores),threads) if threads else len(cores)
                p=self.ctx.Process(target=_worker,args=(wid,uuid,cores,nthreads,meta,role,
                  str(patch),max_context,max_gen,self.jobs,self.replies),name=f"aslm-fast500-{role}-{wid}")
                p.start();self.processes.append(p)
            ready={}
            while len(ready)<len(devices):
                msg=self._receive(900)
                if msg[0]!="ready" or msg[1] in ready:raise RuntimeError("invalid worker initialization response")
                ready[msg[1]]=msg[2]
                # Do not expose physical UUIDs in published results.
                print(f"GPU worker {msg[1]+1}/{len(devices)} ready | {msg[2]['gpu']} | {msg[2]['cpu_count']} allocated CPU threads",flush=True)
            self.info=[ready[i] for i in range(len(devices))]
            if len({r["gpu"] for r in self.info})!=1:raise RuntimeError("mixed GPU models cannot resume the same V15 numerical protocol")
            if len({r["parameters"] for r in self.info})!=1:raise RuntimeError("model replicas disagree")
            ref=self.info[0]
            for r in self.info[1:]:
                if r["probe"]!=ref["probe"] or len(r["scores"])!=len(ref["scores"]) or any(
                   a[1]!=b[1] or not math.isclose(a[0],b[0],rel_tol=0.,abs_tol=.001)
                   for a,b in zip(r["scores"],ref["scores"])):
                    raise RuntimeError("replica numerical smoke probe disagrees")
            print("Cross-GPU greedy/likelihood smoke passed.",flush=True)
        except BaseException:
            self.close(force=True);raise

    def _receive(self,timeout):
        start=time.monotonic()
        while True:
            try:msg=self.replies.get(timeout=2)
            except queue.Empty:
                dead=[p.name for p in self.processes if p.exitcode is not None]
                if dead:raise RuntimeError("GPU workers exited: "+", ".join(dead))
                if time.monotonic()-start>timeout:raise TimeoutError("GPU worker did not report progress")
                continue
            if msg[0]=="error":raise RuntimeError(f"GPU worker {msg[1]} failed:\n{msg[2]}")
            return msg

    def call(self,method,requests):
        if not self.healthy:raise RuntimeError("worker pool failed; resume evaluation")
        args=[tuple(req.args) for req in requests]
        if not args:return []
        chunks=work_chunks(method,args,len(self.processes),self.generation_chunk)
        results=[None]*len(args);seen=set();finished=set();started=time.monotonic()
        # Bounded outstanding work prevents a giant queue and permits dynamic
        # load balancing when some generations stop early.
        try:
            pending=iter(enumerate(chunks))
            def submit():
                item=next(pending,None)
                if item is not None:self.jobs.put((item[0],method,item[1]))
            for _ in range(min(len(chunks),2*len(self.processes))):submit()
            report_at=0
            while len(finished)<len(chunks):
                msg=self._receive(900)
                if msg[0]!="result":raise RuntimeError("unexpected worker response")
                _,wid,jid,indexes,values,truncated=msg
                if jid in finished or not 0<=jid<len(chunks):raise RuntimeError("duplicate/invalid job response")
                if indexes!=[i for i,_ in chunks[jid]]:raise RuntimeError("job response request IDs differ")
                restore_reply(results,indexes,values,seen)
                finished.add(jid);self.truncated+=truncated
                submit()
                if len(seen)-report_at>=10 or len(seen)==len(args):
                    elapsed=time.monotonic()-started
                    eta=(len(args)-len(seen))*elapsed/max(1,len(seen))
                    print(f"Parallel {method} {len(seen)}/{len(args)} | GPUs={len(self.processes)} | ETA {eta:.0f}s",flush=True)
                    report_at=len(seen)
            if len(seen)!=len(args):raise RuntimeError("incomplete request coverage")
            return results
        except BaseException:
            self.healthy=False
            raise

    def close(self,force=False):
        if force or not self.healthy:
            for p in self.processes:
                if p.is_alive():p.terminate()
        else:
            for _ in self.processes:self.jobs.put(None)
        for p in self.processes:
            p.join(15)
            if p.is_alive():p.terminate();p.join(5)
            if p.is_alive():p.kill();p.join()
        # Avoid blocking on a feeder thread if workers were interrupted.
        self.jobs.cancel_join_thread();self.replies.cancel_join_thread()
        self.jobs.close();self.replies.close()

    def __enter__(self):return self
    def __exit__(self,kind,value,tb):self.close(force=kind is not None)


def proxy_adapter(pool,tokenizer,max_context,max_gen):
    from .v13_quality import make_adapter
    class NoLocalModel:
        def forward(self,input_ids,logits_to_keep=1):raise RuntimeError("proxy cannot execute local inference")
    proxy=make_adapter(NoLocalModel(),tokenizer,"cpu",max_context,max_gen)
    def remote(method,requests,**kwargs):
        result=pool.call(method,requests)
        proxy.truncated=pool.truncated
        return result
    proxy.loglikelihood=lambda requests,**kw:remote("loglikelihood",requests,**kw)
    proxy.loglikelihood_rolling=lambda requests,**kw:remote("loglikelihood_rolling",requests,**kw)
    proxy.generate_until=lambda requests,**kw:remote("generate_until",requests,**kw)
    return proxy
