"""Probe the actual CUDA arithmetic instead of assuming a GPU generation."""
import torch

PRECISIONS=("auto","bfloat16","float16")


def choose(requested, capability, bf16_works, fp16_works):
    if requested not in PRECISIONS:raise ValueError("unknown precision")
    options={"bfloat16": bool(bf16_works and capability[0]>=8), "float16":bool(fp16_works)}
    if requested=="auto":
        for name in ("bfloat16","float16"):
            if options[name]:return name
    elif options[requested]:return requested
    raise RuntimeError(f"No supported native arithmetic for {requested}: capability={capability}, probes={options}")


def probe(device,requested="auto"):
    if device.type!="cuda":raise ValueError("CUDA device required")
    cap=torch.cuda.get_device_capability(device)
    def works(dtype):
        try:
            with torch.no_grad(),torch.autocast(device_type="cuda",dtype=dtype):
                x=torch.ones((16,16),device=device,dtype=torch.float32)
                y=x@x
                torch.cuda.synchronize(device)
                return y.dtype==dtype and bool(torch.isfinite(y).all()) and float(y[0,0])==16.
        except (RuntimeError,NotImplementedError):
            return False
    # Capability distinguishes native BF16 from software emulation.
    bf=works(torch.bfloat16) if cap[0]>=8 else False
    fp=works(torch.float16) if requested=="float16" or not bf else True
    free,total=torch.cuda.mem_get_info(device)
    info={"gpu":torch.cuda.get_device_name(device),"capability":list(cap),
          "gpu_capacity_gib":total/2**30,"gpu_free_gib":free/2**30,
          "torch":str(torch.__version__),"cuda":torch.version.cuda,
          "native_bf16_matmul":bf,"fp16_matmul":fp if requested=="float16" or not bf else None,
          "requested_precision":requested}
    try:name=choose(requested,cap,bf,fp)
    except RuntimeError as exc:raise RuntimeError(f"{exc}; device={info}") from exc
    info["precision"]=name
    return getattr(torch,name),info
