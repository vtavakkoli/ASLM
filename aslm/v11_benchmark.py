"""Replay a native V0.10 or V0.11 checkpoint with controlled execution backends."""
import argparse
import gc
import json
import os
from pathlib import Path
CPU_AFFINITY_AT_START=len(os.sched_getaffinity(0)) if hasattr(os,"sched_getaffinity") else None
import torch
from .v10 import freeze10
from .v10_benchmark import load_checkpoint,evaluate,hardware,tasks_digest
from .v10_data import packed_windows,digest
from .v08_data import prepare_tasks
from .v11_delta import DeltaSpectralLM,DeltaConfig
from .v11_ops import optimize
from .smol_benchmark import write_report


def load_any(folder,device,dtype):
    folder=Path(folder)
    meta=json.loads((folder/"metadata.json").read_text())
    if meta.get("architecture")!="delta-spectral-hybrid":
        model,tok,meta=load_checkpoint(folder,device,dtype)
        return model,tok,{**meta,"architecture":"v10-native"}
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(folder,trust_remote_code=False)
    model=DeltaSpectralLM(DeltaConfig(**meta["delta_config"]))
    state=torch.load(folder/"weights.pt",map_location="cpu",weights_only=True)
    model.load_state_dict(state,strict=True);del state;gc.collect()
    model=model.to(device);freeze10(model,dtype);model=model.to(dtype=dtype)
    return model.eval(),tok,meta


@torch.inference_mode()
def cache_measurement(model,ids,device):
    if not isinstance(model,DeltaSpectralLM):return None
    ids=ids.to(device,dtype=torch.long)[None]
    return {str(n):model.cache_bytes(model(ids[:,:n],use_cache=True,logits_to_keep=1).past_key_values)
            for n in sorted(set([1,ids.shape[1]//2,ids.shape[1]])) if n>0}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--backend",choices=("reference","cpu-native","cuda-gather","cuda-fused","int8"),default="reference")
    p.add_argument("--delta-backend",choices=("torch","triton"),default="torch")
    p.add_argument("--device",default="cuda:0");p.add_argument("--dtype",choices=("float32","bfloat16"),default="bfloat16")
    p.add_argument("--threads",type=int,default=4);p.add_argument("--profile",action="store_true")
    p.add_argument("--corpus",choices=("synthetic","wikitext103"),default="wikitext103")
    p.add_argument("--suite",choices=("fast50","all"),default="all");p.add_argument("--limit",type=int,default=50)
    p.add_argument("--windows",type=int,default=50);p.add_argument("--context",type=int,default=128)
    p.add_argument("--prompts",type=int,default=5);p.add_argument("--prompt-tokens",type=int,default=64)
    p.add_argument("--tokens",type=int,default=64);p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--fold",type=int,default=2);p.add_argument("--eval-seed",type=int,default=2027)
    p.add_argument("--output",required=True)
    a=p.parse_args()
    if min(a.limit,a.windows,a.context-1,a.threads,a.prompts,a.prompt_tokens,a.tokens,a.repeats)<1 or a.limit>50 or a.prompts>a.windows or a.fold<0:
        p.error("invalid evaluation sizes")
    torch.set_num_threads(a.threads);torch.set_float32_matmul_precision("highest");torch.manual_seed(114)
    dtype=getattr(torch,a.dtype)
    model,tok,meta=load_any(a.checkpoint,a.device,dtype)
    if a.corpus!=meta["protocol"]["corpus"]:p.error("corpus must match training")
    if a.delta_backend=="triton":
        if not isinstance(model,DeltaSpectralLM) or not a.device.startswith("cuda"):p.error("delta Triton requires native hybrid on CUDA")
        model.delta_backend("triton")
    report={"version":"0.11","status":"auditing","architecture":meta["architecture"],"model":meta["model"],
            "variant":meta["variant"],"parameter_counts":meta["parameter_counts"],"actual_tokens":meta["actual_tokens"],
            "train_protocol":meta["protocol"],"train_data_sha256":meta["train_data_sha256"],
            "delta_config":meta.get("delta_config"),"recipe":meta.get("recipe"),"backend":a.backend,"delta_backend":a.delta_backend,
            "hardware":hardware(a.device)}
    # Concurrent screening timings are not independent speed confirmations.
    parallel_workers=int(os.environ.get("ASLM_CPU_SCREEN_WORKERS","1"))
    if torch.device(a.device).type=="cpu" and parallel_workers>1:
        report["measurement_context"]={"mode":"parallel-cpu-screen","workers":parallel_workers,
                                       "affinity_threads":CPU_AFFINITY_AT_START}
        if report["measurement_context"]["affinity_threads"]!=a.threads:
            raise RuntimeError("CPU screening affinity does not match thread budget")
    # Compute only an output digest, never export prompts/outputs or local paths.
    windows=packed_windows(tok,a.corpus,"test",a.windows,a.context,a.eval_seed,skip=a.fold*a.windows)
    tasks=prepare_tasks(tok,a.suite,a.limit,a.eval_seed,a.device,max(512,a.context),a.fold)
    report["evaluation"]={"device":torch.device(a.device).type,"dtype":a.dtype,"threads":a.threads,"corpus":a.corpus,
                          "suite":a.suite,"limit":a.limit,"windows":a.windows,"context":a.context,"prompts":a.prompts,
                          "prompt_tokens":a.prompt_tokens,"tokens":a.tokens,"repeats":a.repeats,"eval_seed":a.eval_seed,
                          "fold":a.fold,"test_data_sha256":digest(windows),"task_data_sha256":tasks_digest(tasks)}
    write_report(a.output,report)
    audit=optimize(model,a.backend,meta["variant"],a.device,dtype,a.profile)
    report["operator_audit"]=audit;write_report(a.output,report)
    if audit["failures"]:
        raise RuntimeError(f"{audit['failures']} packed layer parity failures; see numerical report")
    report["status"]="evaluating"
    report["cache_bytes_by_prefix"]=cache_measurement(model,windows[0],a.device)
    write_report(a.output,report)
    r,_=evaluate(model,tok,tasks,windows,a)
    opaque=audit["opaque_cpu_int8_payload_bytes_estimate"]
    r["storage"]["opaque_cpu_int8_payload_bytes_estimate"]=opaque
    r["storage"]["logical_tensor_and_cache_bytes_estimate"]=r["storage"]["model_and_execution_cache_bytes"]+opaque
    report["full"]=r;report["status"]="completed";write_report(a.output,report)
    print(json.dumps({"variant":meta["variant"],"backend":a.backend,"delta_backend":a.delta_backend,
                      "full":r},indent=2),flush=True)


if __name__=="__main__":main()
