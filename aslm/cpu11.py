"""Small runtime-built C ABI kernel; no libtorch build or machine-specific flags."""
import ctypes
import fcntl
import hashlib
import os
from pathlib import Path
import platform
import subprocess
import tempfile
from functools import lru_cache


@lru_cache(maxsize=1)
def library():
    src=Path(__file__).with_name("native11.cpp")
    compiler=os.environ.get("CXX","g++")
    version=subprocess.check_output([compiler,"--version"]).splitlines()[0]
    key=hashlib.sha256(src.read_bytes()+version+platform.machine().encode()).hexdigest()[:20]
    root=Path(os.environ.get("ASLM_NATIVE_CACHE",Path.home()/".cache"/"aslm-native"))
    root.mkdir(parents=True,exist_ok=True)
    lib=root/f"v11-{key}.so"
    with (root/f"{key}.lock").open("w") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not lib.exists():
            fd,tmp=tempfile.mkstemp(suffix=".so",dir=root);os.close(fd)
            try:
                subprocess.run([compiler,"-O3","-std=c++17","-fPIC","-shared",str(src),"-o",tmp],check=True)
                os.replace(tmp,lib)
            finally:
                Path(tmp).unlink(missing_ok=True)
    dll=ctypes.CDLL(str(lib))
    args=[ctypes.c_void_p]*4+[ctypes.c_int]*4
    for name in ("aslm11_f32","aslm11_bf16"):
        fn=getattr(dll,name);fn.argtypes=args;fn.restype=None
    dll.aslm11_avx512.argtypes=[];dll.aslm11_avx512.restype=ctypes.c_int
    return dll


def capability():
    return "avx512" if library().aslm11_avx512() else "scalar"


def selected(x,idx,basis,tiles,c,spectral):
    import torch
    if x.device.type!="cpu" or x.dtype not in (torch.float32,torch.bfloat16):
        raise ValueError("native CPU projection expects CPU FP32/BF16")
    if idx.device.type!="cpu" or idx.dtype!=torch.int32 or idx.numel()!=tiles*c or not idx.is_contiguous():
        raise ValueError("invalid native CPU index layout")
    if basis.device.type!="cpu" or basis.dtype!=torch.float32 or basis.numel()!=tiles*c*8 or not basis.is_contiguous():
        raise ValueError("invalid native CPU basis layout")
    x=x.contiguous().reshape(-1,tiles*8)
    y=torch.empty((len(x),tiles*c),device=x.device,dtype=x.dtype)
    fn=library().aslm11_f32 if x.dtype==torch.float32 else library().aslm11_bf16
    fn(x.data_ptr(),idx.data_ptr(),basis.data_ptr(),y.data_ptr(),len(x),tiles,c,int(spectral))
    return y
