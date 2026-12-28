"""GPU decode profiling and matched quality-gated performance confirmation."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import time
from .v13_protocol import VERSION,checkpoint_fingerprint,digest,quality_gate,write_json
from .v13_quality import load_model

CONFIRM_PROMPTS=("A solar panel converts","The first step in solving an equation is","In the history of science",
                 "Consider a function that","The reason forests are important is")

PROMPTS=("Artificial intelligence is","Quantum computing provides",
         "The capital of Austria is","Python is a programming language",
         "The following is a short explanation of the scientific method:")


def hardware(device):
    import torch
    p=torch.cuda.get_device_properties(device)
    return {"name":p.name,"memory_bytes":p.total_memory,"capability":[p.major,p.minor],
            "torch":str(torch.__version__),"cuda":torch.version.cuda}


def accept_speed(ref,new,gate):
    reasons=list(gate["reasons"])
    for key in ("checkpoint_id","protocol","gpu","manifest_id"):
        if ref.get(key)!=new.get(key):reasons.append(f"{key} mismatch")
    if ref.get("engine")!="reference":reasons.append("not a reference measurement")
    if not ref.get("stable") or not new.get("stable"):reasons.append("unstable repeated generation")
    if ref.get("decode_sha256")!=new.get("decode_sha256"):reasons.append("generated token mismatch")
    if ref.get("repeats",0)<3 or new.get("repeats",0)<3:reasons.append("at least 3 repeats required")
    speedup=new["tokens_per_second"]/ref["tokens_per_second"]
    return {"passed":not reasons,"exact":ref.get("decode_sha256")==new.get("decode_sha256"),
            "speedup":speedup,"eligible_for_confirmation":not reasons and speedup>1,"eligible_for_speedup_claim":False,
            "reasons":reasons,"scope":"same-checkpoint GPU screen; independent confirmation still required"}


def run(a):
    import torch
    import inspect
    from .v13_gpu import apply_engine,GraphDecoder
    if not a.device.startswith("cuda") or not torch.cuda.is_available():raise RuntimeError("CUDA required")
    qr=json.loads(Path(a.quality_report).read_text())
    if qr.get("status")!="completed" or qr.get("engine")!="reference":
        raise RuntimeError("complete reference standard quality evaluation required before performance testing")
    if qr["protocol"]["dtype"]!=a.dtype:raise ValueError("quality/speed dtype mismatch")
    candidate=None;gate={"passed":True,"reasons":[]}
    if a.engine!="reference":
        if not a.candidate_quality_report or not a.reference_speed_report:raise ValueError("candidate quality and reference speed reports required")
        candidate=json.loads(Path(a.candidate_quality_report).read_text())
        if candidate.get("engine")!=a.engine:raise ValueError("candidate engine mismatch")
        gate=quality_gate(qr,candidate)
        # Rejected optimizations are diagnosable without mislabeling a speedup.
        if not gate["passed"]:
            write_json(a.output,{"version":VERSION,"status":"quality_rejected","engine":a.engine,"quality_gate":gate})
            print("QUALITY GATE REJECTED",gate["reasons"],flush=True);return 2
    torch.set_num_threads(a.threads);torch.manual_seed(a.seed)
    model,tok,identity=load_model(a.checkpoint,a.model,a.device,getattr(torch,a.dtype))
    if qr.get("checkpoint_id")!=identity.get("checkpoint_id") or qr["model"]!=identity["model"] or qr.get("revision")!=identity.get("revision"):
        raise ValueError("quality checkpoint/model mismatch")
    if a.engine!="reference" and not identity["native"]:raise ValueError("native optimization requires native checkpoint")
    changes=apply_engine(model,a.engine)
    device=torch.device(a.device)
    prompts=CONFIRM_PROMPTS if a.prompt_set=="confirmation" else PROMPTS
    inputs=[torch.tensor([tok.encode(p,add_special_tokens=False)],device=device) for p in prompts]
    graph=GraphDecoder(model,max(x.shape[1] for x in inputs)+a.tokens) if a.engine=="graph" else None
    supports_keep="logits_to_keep" in inspect.signature(model.forward).parameters

    @torch.inference_mode()
    def generate(x,n):
        if graph is not None:return graph.generate(x,n)
        kwargs={"input_ids":x,"use_cache":True}
        if supports_keep:kwargs["logits_to_keep"]=1
        out=model(**kwargs);ids=[]
        for i in range(n):
            t=out.logits[:,-1].argmax(-1,keepdim=True);ids.append(t)
            if i+1<n:
                kwargs={"input_ids":t,"use_cache":True,"past_key_values":out.past_key_values}
                if supports_keep:kwargs["logits_to_keep"]=1
                out=model(**kwargs)
        return torch.cat(ids,1)

    # Warm up model, kernels and graph separately from measured repeats.
    for x in inputs:generate(x,min(a.tokens,8))
    torch.cuda.synchronize(device);torch.cuda.reset_peak_memory_stats(device)
    durations=[];hashes=[];rows=[]
    sync=lambda:torch.cuda.synchronize(device)
    for r in range(a.repeats):
        start=time.perf_counter();outputs=[]
        for x in inputs:
            sync();t=time.perf_counter();out=generate(x,a.tokens);sync()
            rows.append({"repeat":r,"prompt_tokens":x.shape[1],"generated_tokens":a.tokens,"seconds":time.perf_counter()-t})
            outputs.append(out.tolist()[0])
        durations.append(sum(x["seconds"] for x in rows if x["repeat"]==r))
        hashes.append(digest(outputs))
        print(f"Repeat {r+1}/{a.repeats}: {len(inputs)*a.tokens/durations[-1]:.2f} tok/s | ETA {(a.repeats-r-1)*statistics.mean(durations):.0f}s",flush=True)
    med=statistics.median(durations)
    report={"version":VERSION,"status":"completed",**identity,"engine":a.engine,
            "manifest_id":qr["manifest_id"],"excluded_manifest_id":qr.get("excluded_manifest_id"),"quality_gate":gate,"gpu":hardware(device),
            "protocol":{"dtype":a.dtype,"prompts_sha256":digest(prompts),"new_tokens":a.tokens,
                        "prompt_lengths":[x.shape[1] for x in inputs],"mode":"fixed-length cached greedy including prefill",
                        "seed":a.seed},"repeats":a.repeats,"seconds_median":med,
            "tokens_per_second":len(inputs)*a.tokens/med,"stable":len(set(hashes))==1,
            "decode_sha256":hashes[0],"repeat_sha256":hashes,"rows":rows,"engine_changes":changes,
            "peak_cuda_bytes":torch.cuda.max_memory_allocated(device),
            "graph_capture_seconds":graph.capture_seconds if graph is not None else 0.}
    if a.engine!="reference":
        ref=json.loads(Path(a.reference_speed_report).read_text());report["comparison"]=accept_speed(ref,report,gate)
    if a.profile:
        # Diagnostic only, never included in the measured throughput.
        try:
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as prof:
                with torch.profiler.record_function("aslm_cuda_decode"):
                    generate(inputs[0],min(16,a.tokens));sync()
            events=sorted(prof.key_averages(),key=lambda e:getattr(e,"self_device_time_total",0),reverse=True)
            report["cuda_profile"]=[{"op":e.key,"calls":e.count,"self_cuda_us":getattr(e,"self_device_time_total",0),
                                      "self_host_dispatch_us":e.self_cpu_time_total} for e in events[:30]]
        except Exception as exc:report["profile_error"]=f"{type(exc).__name__}: {exc}"[:500]
    write_json(a.output,report)
    print(json.dumps({k:v for k,v in report.items() if k in ("engine","tokens_per_second","stable","comparison","peak_cuda_bytes")},indent=2),flush=True)
    return 0


def main():
    p=argparse.ArgumentParser(description=__doc__);src=p.add_mutually_exclusive_group(required=True)
    src.add_argument("--checkpoint");src.add_argument("--model")
    p.add_argument("--quality-report",required=True);p.add_argument("--candidate-quality-report");p.add_argument("--reference-speed-report")
    p.add_argument("--engine",choices=("reference","packed","grouped","triton","int8","graph"),default="reference")
    p.add_argument("--device",default="cuda:0");p.add_argument("--dtype",choices=("bfloat16","float32"),default="bfloat16")
    p.add_argument("--tokens",type=int,default=128);p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--seed",type=int,default=2027);p.add_argument("--threads",type=int,default=4)
    p.add_argument("--prompt-set",choices=("screen","confirmation"),default="screen");p.add_argument("--profile",action="store_true");p.add_argument("--output",required=True)
    a=p.parse_args()
    if min(a.tokens,a.repeats,a.threads)<1 or a.seed<0:p.error("invalid measurement settings")
    return run(a)


if __name__=="__main__":raise SystemExit(main())
