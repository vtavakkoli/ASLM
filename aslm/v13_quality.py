"""Standard benchmark Fast-50 screening for native ASLM and pretrained GPU controls."""
import argparse
from collections import defaultdict
import gc
import inspect
import json
import math
from pathlib import Path
import time

from .v13_protocol import (CATALOG,CORE,HARNESS_VERSION,VERSION,checkpoint_fingerprint,
                           digest,weighted_metrics,write_json,active_leaves,retained_quality_rows)
from .v13_tasks import check_harness,doc_hash,load_tasks,make_manifest,validate_manifest,make_manager


def load_model(checkpoint,model_id,device,dtype):
    import torch
    if torch.device(device).type!="cuda" or not torch.cuda.is_available():
        raise RuntimeError("V0.13 quality/performance benchmarking requires CUDA")
    if checkpoint:
        from .v11_benchmark import load_any
        model,tok,meta=load_any(checkpoint,device,dtype)
        identity={"model":meta["model"],"parameter_counts":meta.get("parameter_counts"),"checkpoint_id":checkpoint_fingerprint(checkpoint),
                  "training_tokens":meta["actual_tokens"],"native":True}
    else:
        from transformers import AutoModelForCausalLM,AutoTokenizer
        tok=AutoTokenizer.from_pretrained(model_id,trust_remote_code=False)
        model=AutoModelForCausalLM.from_pretrained(model_id,dtype=dtype,trust_remote_code=False).to(device).eval()
        identity={"model":model_id,"revision":getattr(model.config,"_commit_hash",None),
                  "checkpoint_id":None,"native":False,"parameters":sum(p.numel() for p in model.parameters())}
    model.eval()
    return model,tok,identity


def make_adapter(model,tok,device,max_context,max_gen,*,graph=None):
    """Use the harness's token-pair encoding and evaluator with a no-padding LM adapter."""
    import torch
    from lm_eval.api.model import TemplateLM
    from lm_eval import utils

    class Adapter(TemplateLM):
        def __init__(self):
            super().__init__()
            self.model=model;self.tokenizer=tok
            self._device=torch.device(device);self._max_length=max_context
            self._max_gen_toks=max_gen;self.truncated=0;self.requests=0
            self.keep_supported="logits_to_keep" in inspect.signature(model.forward).parameters

        @property
        def eot_token_id(self):
            value=tok.eos_token_id if tok.eos_token_id is not None else tok.bos_token_id
            if value is None:raise ValueError("tokenizer lacks EOS/BOS")
            return value

        @property
        def prefix_token_id(self):return tok.bos_token_id if tok.bos_token_id is not None else self.eot_token_id
        @property
        def max_length(self):return self._max_length
        @property
        def max_gen_toks(self):return self._max_gen_toks
        @property
        def batch_size(self):return 1
        @property
        def device(self):return self._device
        @property
        def tokenizer_name(self):return "aslm-v13-raw-text"

        def tok_encode(self,string,add_special_tokens=None,**kwargs):
            return tok.encode(string,add_special_tokens=bool(add_special_tokens))

        def tok_decode(self,tokens,**kwargs):return tok.decode(tokens,**kwargs)

        @torch.inference_mode()
        def _loglikelihood_tokens(self,requests,**kwargs):
            # One forward for identical input token IDs (usually all letter choices).
            # Cache only within one call, not across models/tasks.
            groups=defaultdict(list);result=[None]*len(requests)
            for i,(_,context,continuation) in enumerate(requests):
                self.requests+=1
                if not continuation:raise ValueError("empty continuation after tokenization")
                if len(continuation)>self.max_length:raise ValueError("continuation exceeds context")
                if not context:context=[self.prefix_token_id]
                ids=context+continuation[:-1]
                if len(ids)>self.max_length:
                    self.truncated+=1;ids=ids[-self.max_length:]
                groups[tuple(ids)].append((i,continuation))
            for j,(ids,choices) in enumerate(groups.items(),1):
                x=torch.tensor([ids],device=self.device,dtype=torch.long)
                keep=max(len(c) for _,c in choices)
                kwargs={"input_ids":x,"use_cache":False}
                if self.keep_supported:kwargs["logits_to_keep"]=keep
                logits=self.model(**kwargs).logits[0,-keep:].float()
                if not torch.isfinite(logits).all():raise FloatingPointError("nonfinite evaluation logits")
                logp=logits.log_softmax(-1);greedy=logits.argmax(-1)
                for i,c in choices:
                    target=torch.tensor(c,device=self.device)
                    row=logp[-len(c):].gather(-1,target[:,None]).sum()
                    result[i]=(float(row),bool(torch.equal(greedy[-len(c):],target)))
                if j%25==0 or j==len(groups):
                    print(f"Likelihood {j}/{len(groups)} unique inputs ({len(requests)} requests)",flush=True)
            return result

        def loglikelihood_rolling(self,requests,**kwargs):
            results=[]
            for req in requests:
                ids=self.tok_encode(req.args[0])
                windows=[utils.make_disjoint_window(pair) for pair in utils.get_rolling_token_windows(
                    token_list=ids,prefix_token=self.prefix_token_id,max_seq_len=self.max_length,context_len=1)]
                results.append(sum(ll for ll,_ in self._loglikelihood_tokens(
                    [(None,list(ctx),list(cont)) for ctx,cont in windows])))
            return results

        @torch.inference_mode()
        def generate_until(self,requests,**kwargs):
            results=[];started=time.monotonic()
            for i,req in enumerate(requests,1):
                text,gen=req.args;gen=dict(gen)
                if gen.get("do_sample",False) or float(gen.get("temperature",0) or 0)>0:
                    raise ValueError("V0.13 initial quality screen is greedy, non-thinking")
                nt=min(int(gen.get("max_gen_toks",self.max_gen_toks)),self.max_gen_toks)
                if nt<=0:raise ValueError("invalid generation length")
                until=gen.get("until",[]) or []
                if isinstance(until,str):until=[until]
                until=[s for s in until if s]
                ids=self.tok_encode(text) or [self.prefix_token_id]
                if len(ids)>self.max_length-nt:
                    self.truncated+=1;ids=ids[-(self.max_length-nt):]
                self.requests+=1
                x=torch.tensor([ids],device=self.device,dtype=torch.long)
                emitted=[]
                if graph is not None:
                    # Graph engine runs the full fixed-size decode; apply the same
                    # EOS / stopping policy afterward for quality, not timing.
                    tail=graph.generate(x,nt).tolist()[0]
                    for t in tail:
                        if t==self.eot_token_id:break
                        emitted.append(t)
                else:
                    call={"input_ids":x,"use_cache":True}
                    if self.keep_supported:call["logits_to_keep"]=1
                    out=self.model(**call)
                    for step in range(nt):
                        t=out.logits[:,-1].argmax(-1,keepdim=True)
                        ti=int(t.item())
                        if ti==self.eot_token_id:break
                        emitted.append(ti)
                        if until and any(s in tok.decode(emitted,skip_special_tokens=True) for s in until):break
                        if step+1<nt:
                            call={"input_ids":t,"use_cache":True,"past_key_values":out.past_key_values}
                            if self.keep_supported:call["logits_to_keep"]=1
                            out=self.model(**call)
                answer=tok.decode(emitted,skip_special_tokens=True)
                positions=[answer.find(s) for s in until if s in answer]
                if positions:answer=answer[:min(positions)]
                results.append(answer)
                if i%5==0 or i==len(requests):print(f"Generation {i}/{len(requests)} | ETA {(len(requests)-i)*(time.monotonic()-started)/i:.0f}s",flush=True)
            return results
    return Adapter()


def summarize_harness(result,selection):
    scores=[];leafs={}
    for task,info in selection.items():
        n=len(info["indices"])
        if n<1:raise ValueError(f"{task}: empty sample selection")
        metrics={k:float(v) for k,v in result["results"][task].items()
                 if k!="alias" and "stderr" not in k and isinstance(v,(int,float)) and math.isfinite(v)}
        samples=result.get("samples",{}).get(task,[])
        if len(samples)!=n or not metrics:raise RuntimeError(f"{task}: unexpected sample/metric count {len(samples)}/{n}")
        if {s["doc_id"] for s in samples}!=set(info["indices"]):raise RuntimeError(f"{task}: evaluated document IDs differ from manifest")
        scores.append((n,metrics))
        per_example={}
        for sample in samples:
            key=str(sample["doc_id"])+":"+str(sample["filter"])
            per_example[key]={k:sample[k] for k in sample["metrics"] if k in sample}
        leafs[task]={"samples":n,"metrics":metrics,"per_example":per_example}
    return weighted_metrics(scores),leafs


def evaluate(a, *, loaded=None, adapter_override=None, gpu_override=None, parallel_meta=None):
    import torch
    import lm_eval
    from lm_eval.tasks import TaskManager
    from .v13_gpu import apply_engine,GraphDecoder
    manifest=json.loads(Path(a.manifest).read_text());validate_manifest(manifest);check_harness()
    if a.max_context<=a.max_gen:raise ValueError("max-context must exceed max-gen")
    torch.set_num_threads(a.threads);torch.manual_seed(manifest["seed"])
    dtype=getattr(torch,a.dtype)
    model,tok,identity=loaded if loaded is not None else load_model(a.checkpoint,a.model,a.device,dtype)
    if a.engine!="reference" and not identity["native"]:raise ValueError("native optimization requires native checkpoint")
    if adapter_override is None:
        changes=apply_engine(model,a.engine)
        graph=GraphDecoder(model,a.max_context) if a.engine=="graph" else None
        adapter=make_adapter(model,tok,a.device,a.max_context,a.max_gen,graph=graph)
    else:
        if loaded is None or a.engine!="reference" or gpu_override is None:
            raise ValueError("parallel evaluator requires a supplied reference adapter and GPU identity")
        changes={"engine":"reference"}
        adapter=adapter_override
    manager=make_manager()
    report={"version":VERSION,"status":"running",**identity,"engine":a.engine,
            "manifest_id":manifest["manifest_id"],"excluded_manifest_id":manifest.get("excluded_manifest_id"),"harness":HARNESS_VERSION,
            "protocol":{"prompt":"raw shared text, no chat template","shots":a.fewshot,
                "mode":"raw-prompt greedy, likelihood for multiple choice; no thinking protocol",
                "max_context":a.max_context,"max_gen":a.max_gen,"dtype":a.dtype,
                "seed":manifest["seed"],"limit_per_benchmark":manifest["limit_per_benchmark"]},
            "gpu":gpu_override if gpu_override is not None else {"name":torch.cuda.get_device_name(torch.device(a.device))},
            "engine_changes":changes,"benchmarks":{}}
    if parallel_meta is not None:report["parallel"]=parallel_meta
    if a.resume:
        previous=json.loads(Path(a.output).read_text())
        report["benchmarks"]=retained_quality_rows(previous,report,manifest)
        print(f"Resume retained {len(report['benchmarks'])}/{len(manifest['benchmarks'])} completed benchmarks",flush=True)
    write_json(a.output,report)
    for name,row in manifest["benchmarks"].items():
        if name in report["benchmarks"]:
            print(f"SKIP {name}: validated previous result",flush=True);continue
        started=time.monotonic();before=adapter.truncated
        if row["status"]!="ready":
            report["benchmarks"][name]={"status":"unavailable","error":row.get("error")}
            write_json(a.output,report);continue
        print(f"START {name}: {row['samples']} examples",flush=True)
        try:
            chosen=active_leaves(row)
            skipped=len(row["leaves"])-len(chosen)
            if skipped:print(f"{name}: excluded {skipped} empty legacy tasks; original sample IDs unchanged",flush=True)
            tasks=load_tasks([v["spec"] for v in chosen.values()],manager)
            if set(tasks)!=set(chosen):raise RuntimeError("task resolution changed")
            for key,info in chosen.items():
                if doc_hash(tasks[key],info["indices"])!=info["doc_sha256"]:
                    raise RuntimeError(f"Dataset content changed: {key}")
            samples={k:v["indices"] for k,v in chosen.items()}
            result=lm_eval.simple_evaluate(model=adapter,tasks=list(tasks.values()),
                samples=samples,num_fewshot=a.fewshot,batch_size=1,device=a.device,
                task_manager=manager,bootstrap_iters=0,log_samples=True,apply_chat_template=False,
                gen_kwargs={"do_sample":False,"temperature":0.0,"max_gen_toks":a.max_gen},
                random_seed=manifest["seed"],numpy_random_seed=manifest["seed"],
                torch_random_seed=manifest["seed"],fewshot_random_seed=manifest["seed"],
                confirm_run_unsafe_code=False)
            metrics,leaves=summarize_harness(result,chosen)
            report["benchmarks"][name]={"status":"completed","samples":row["samples"],
                "sample_id":row["selection_id"],"task_source":row.get("task_source"),"metrics":metrics,"leaf_metrics":leaves,
                "truncated_requests":adapter.truncated-before,"seconds":time.monotonic()-started}
            del result,tasks;gc.collect()
            print(f"END {name}: {metrics}",flush=True)
        except Exception as exc:
            report["benchmarks"][name]={"status":"failed","error":f"{type(exc).__name__}: {exc}"[:700],
                "seconds":time.monotonic()-started}
            print(f"FAILED {name}: {exc!r}",flush=True)
            # Do not keep CUDA graph memory after a failed capture.
            if isinstance(exc,torch.cuda.OutOfMemoryError):torch.cuda.empty_cache()
        write_json(a.output,report)
    report["status"]="completed" if all(r["status"]=="completed" for r in report["benchmarks"].values()) else "partial"
    write_json(a.output,report)
    print(f"Quality evaluation {report['status']}",flush=True)
    return 0 if report["status"]=="completed" else 1


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest="action",required=True)
    m=sub.add_parser("prepare");m.add_argument("--benchmarks",nargs="+",choices=tuple(CATALOG),default=list(CORE))
    m.add_argument("--exclude-manifest");m.add_argument("--limit",type=int,default=50);m.add_argument("--seed",type=int,default=2027);m.add_argument("--output",required=True)
    e=sub.add_parser("evaluate");src=e.add_mutually_exclusive_group(required=True);src.add_argument("--checkpoint");src.add_argument("--model")
    e.add_argument("--manifest",required=True);e.add_argument("--output",required=True);e.add_argument("--resume",action="store_true",help="retain validated completed benchmarks in existing output")
    e.add_argument("--device",default="cuda:0");e.add_argument("--dtype",choices=("bfloat16","float32"),default="bfloat16")
    e.add_argument("--fewshot",type=int,default=0);e.add_argument("--max-context",type=int,default=2048)
    e.add_argument("--max-gen",type=int,default=256);e.add_argument("--threads",type=int,default=4)
    e.add_argument("--engine",choices=("reference","packed","grouped","triton","int8","graph"),default="reference")
    a=p.parse_args()
    if a.action=="prepare":
        if a.limit<1 or a.seed<0 or len(set(a.benchmarks))!=len(a.benchmarks):p.error("invalid sample selection")
        manifest=make_manifest(a.benchmarks,a.limit,a.seed,a.output,a.exclude_manifest);validate_manifest(manifest);return 0
    if min(a.max_context,a.max_gen,a.threads)<1 or a.fewshot!=0 or not a.device.startswith("cuda"):p.error("GPU only; invalid evaluation settings")
    return evaluate(a)


if __name__=="__main__":raise SystemExit(main())
