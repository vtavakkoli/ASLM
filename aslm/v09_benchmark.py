"""V0.9 screening, matched distillation, direct native training and confirmation."""
import argparse
import copy
from dataclasses import asdict
import gc
import json
from pathlib import Path
import torch
from .smol_benchmark import MODEL,write_report
from .smol import model_tensor_bytes
from .v08 import calibrate
from .v08_data import windows,prepare_tasks
from .v08_benchmark import eval_model,summarize,compare,load_model
from .v09 import Recipe09,convert09,pack09,storage09,save09,load09
from .v09_profile import profile_decode
from .v09_train import train09,select_dense_parameters


def evaluation_settings(a):
    return {k:getattr(a,k) for k in ("corpus","suite","limit","windows","context","prompts","prompt_tokens","tokens","repeats","seed")}


def training_settings(a):
    return {k:getattr(a,k) for k in ("steps","calibration","train_windows","lr","temperature","hidden_weight","ce_weight","seed","context","nested","scope","dtype","scratch_size")}


def clear(device):
    gc.collect()
    if torch.device(device).type=="cuda":
        torch.cuda.empty_cache()


def new_scratch(a,tokenizer):
    from transformers import AutoConfig,AutoModelForCausalLM,LlamaConfig
    if a.scratch_size=="smol":
        cfg=AutoConfig.from_pretrained(a.model,trust_remote_code=False)
        if cfg.model_type!="llama":
            raise ValueError("native scratch expects Llama config")
    else:
        cfg=LlamaConfig(vocab_size=len(tokenizer),hidden_size=128,intermediate_size=352,
            num_hidden_layers=4,num_attention_heads=4,num_key_value_heads=2,
            max_position_embeddings=max(1024,a.context+a.tokens),tie_word_embeddings=True,
            bos_token_id=tokenizer.bos_token_id,eos_token_id=tokenizer.eos_token_id,pad_token_id=tokenizer.pad_token_id)
    torch.manual_seed(a.seed)
    return AutoModelForCausalLM.from_config(cfg,attn_implementation="sdpa").to(a.device,dtype=getattr(torch,a.dtype))


def evaluate(model,tokenizer,examples,heldout,a,label):
    data=eval_model(model,tokenizer,examples,heldout,a,label)
    profile=profile_decode(model,heldout[0][:,:min(a.prompt_tokens,a.context-1)],a,label) if a.profile_tokens else None
    return data,profile


def run(a):
    from transformers import AutoTokenizer
    torch.manual_seed(a.seed)
    torch.set_float32_matmul_precision("highest")
    a.dense_int8=False # load_model shared with V0.8
    device=torch.device(a.device)
    recipe=None
    reference=None
    if a.confirm:
        # Confirmation reuses the saved model, seed, dataset and sample sizes;
        # only fold and runtime/profiling backend may differ.
        student,tokenizer,recipe,meta=load09(a.confirm,"cpu","reference")
        for k,v in meta["evaluation"].items():
            setattr(a,k,v)
        a.dtype=meta["training"]["dtype"]
        a.model=meta["source_model"]
        a.dense_int8=False
        a.mode=meta["mode"]
        if a.mode=="scratch" and not a.reference_checkpoint:
            raise ValueError("scratch confirmation requires the paired trained dense checkpoint")
        if a.reference_checkpoint:
            ref_check,_,ref_recipe,refmeta=load09(a.reference_checkpoint,"cpu","reference")
            matched=(ref_recipe is None and refmeta["source_model"]==meta["source_model"]
                     and refmeta["evaluation"]==meta["evaluation"])
            if a.mode=="scratch":
                matched=matched and refmeta["mode"]=="scratch" and refmeta["role"]=="scratch_dense" and refmeta["training"]==meta["training"]
            else:
                # The dense control cannot use nested spectral tiers. Everything
                # else in the data/optimizer protocol must match.
                fields=("steps","calibration","train_windows","lr","temperature","hidden_weight","ce_weight","seed","context","scope","dtype")
                matched=matched and refmeta["mode"]=="dense-distill" and all(refmeta["training"][k]==meta["training"][k] for k in fields)
            if not matched:
                raise ValueError("reference checkpoint does not match candidate training protocol")
            del ref_check;clear("cpu")
        report={"version":"0.9","mode":a.mode,"confirmation":True,"recipe":asdict(recipe) if recipe else None,
                "training_protocol":meta["training"],"status":"loading","evaluation":dict(meta["evaluation"],eval_fold=a.eval_fold),
                "source_model":MODEL if meta["source_model"]==MODEL else "custom_model","candidate_parameters_at_training":meta["candidate_parameters"]}
        # Keep student off GPU while evaluating baseline (peak-memory pairing).
        clear(device)
    else:
        tokenizer=AutoTokenizer.from_pretrained(a.model,trust_remote_code=False)
        if a.mode in ("spectral","scratch"):
            recipe=Recipe09(k=a.k,scope=a.scope,layout=a.layout,selection=a.selection,
                            codec=a.codec,backend=a.backend,activation_dtype=a.activation_dtype,
                            persistent=a.persistent,progressive_tol=a.progressive_tol,native=a.mode=="scratch")
        report={"version":"0.9","mode":a.mode,"confirmation":False,"recipe":asdict(recipe) if recipe else None,
                "training_protocol":training_settings(a),"status":"loading",
                "evaluation":dict(evaluation_settings(a),eval_fold=a.eval_fold),"source_model":MODEL if a.model==MODEL else "custom_model"}
    write_report(a.output,report)
    heldout=windows(tokenizer,a.corpus,"test",a.windows,a.context,a.seed,device,skip=a.eval_fold*a.windows)
    examples=prepare_tasks(tokenizer,a.suite,a.limit,a.seed,device,max(a.context,512),a.eval_fold)

    def update(status,**kwargs):
        report.update(status=status,**kwargs)
        write_report(a.output,report)

    def progress(label):
        def cb(row):
            report[label+"_latest"]=row
            write_report(a.output,report)
        return cb

    def metadata(role,params):
        return {"source_model":a.model,"mode":a.mode,"role":role,
                "evaluation":evaluation_settings(a),"training":training_settings(a),
                "candidate_parameters":params}

    if a.confirm:
        # Reload rather than moving packed CUDA layer objects between devices.
        del student;clear(device)
        if a.reference_checkpoint:
            reference,_,_,_=load09(a.reference_checkpoint,a.device)
            report["reference_kind"]="matched_trained_dense"
        else:
            reference=load_model(a,device)
            report["reference_kind"]="original_pretrained_dense"
        update("evaluating_reference")
        base,bp=evaluate(reference,tokenizer,examples,heldout,a,"Confirmation reference")
        report["reference"]=summarize(base)
        report["reference_profile"]=bp
        del reference;clear(device)
        student,tokenizer,recipe,_=load09(a.confirm,a.device,a.confirm_backend)
        report["recipe"]=asdict(recipe) if recipe else None
    elif a.mode=="scratch":
        # Both models start from the same random seed/config, same data order,
        # token count, optimizer, training steps and precision; no teacher.
        data=windows(tokenizer,a.corpus,"train",a.train_windows,a.context,a.seed,device,skip=a.calibration)
        reference=new_scratch(a,tokenizer)
        update("training_scratch_dense")
        dense_train=train09(reference,data,a.steps,a.lr,progress=progress("dense_train"),label="Scratch dense")
        update("evaluating_scratch_dense",dense_train=dense_train,
               reference_trainable_parameters=dense_train["trainable_parameters"])
        base,bp=evaluate(reference,tokenizer,examples,heldout,a,"Scratch dense")
        report["reference"]=summarize(base);report["reference_profile"]=bp
        if a.save_model:
            save09(reference,tokenizer,None,metadata("scratch_dense",sum(p.numel() for p in reference.parameters())),a.save_model+"-dense")
        del reference;clear(device)
        student=new_scratch(a,tokenizer)
        convert09(student,recipe)
        update("training_native_spectral")
        train=train09(student,data,a.steps,a.lr,nested=a.nested,progress=progress("train"),label="Native spectral")
        report["train"]=train;report["candidate_parameters_at_training"]=sum(p.numel() for p in student.parameters())
        del data;clear(device)
        pack09(student)
    else:
        reference=load_model(a,device)
        report["reference_parameters"]=sum(p.numel() for p in reference.parameters())
        report["reference_tensor_bytes"]=model_tensor_bytes(reference)
        update("evaluating_reference")
        base,bp=evaluate(reference,tokenizer,examples,heldout,a,"Dense reference")
        report["reference"]=summarize(base);report["reference_profile"]=bp
        if a.mode=="reference":
            update("completed")
            return
        calibration=windows(tokenizer,a.corpus,"train",a.calibration,a.context,a.seed,device) if a.calibration else []
        train_data=windows(tokenizer,a.corpus,"train",a.train_windows,a.context,a.seed,device,skip=a.calibration) if a.steps else []
        moments=calibrate(reference,recipe,calibration) if recipe and recipe.selection=="activation" else {}
        student=copy.deepcopy(reference)
        if recipe:
            convert09(student,recipe,moments)
        else:
            # Dense control tunes exactly the same named projections with all
            # coefficients available, using identical training data/objective.
            select_dense_parameters(student,Recipe09(scope=a.scope))
        del moments,calibration
        update("distilling")
        train=train09(student,train_data,a.steps,a.lr,reference,a.temperature,a.hidden_weight,
                      a.ce_weight,a.persistent,a.nested,progress("train"),"Distill "+a.mode)
        report["train"]=train
        report["candidate_parameters_at_training"]=sum(p.numel() for p in student.parameters())
        del reference,train_data;clear(device)
        pack09(student)

    update("evaluating_candidate")
    if a.save_model and not a.confirm:
        save09(student,tokenizer,recipe,metadata("candidate",report["candidate_parameters_at_training"]),a.save_model)
    result,profile=evaluate(student,tokenizer,examples,heldout,a,"Candidate")
    report["summary"]=compare(base,result)
    report["storage"]=storage09(student)
    report["candidate_profile"]=profile
    if recipe and recipe.progressive_tol is not None:
        # A same-checkpoint ablation isolates routing from training, layout,
        # quantization and retention. Full-cap is not a separate trained model.
        from .v09 import ColumnLinear
        routed=[m for m in student.modules() if isinstance(m,ColumnLinear) and m.progressive_tol is not None]
        try:
            for m in routed:
                m.progressive_tol=None
                m.budget_counts=None
                m._cache.clear()
            full,full_profile=evaluate(student,tokenizer,examples,heldout,a,"Same checkpoint full cap")
            report["progressive_vs_full"]=compare(full,result)
            report["full_cap_profile"]=full_profile
        finally:
            for m in routed:
                m.progressive_tol=recipe.progressive_tol
                m._cache.clear()
    report["confirmation_note"]=("External task samples and WikiText windows disjoint at fixed sizes/seed; Fast50 fixed."
                                if a.confirm else "Selection fold only, not independent confirmation.")
    update("completed")
    print(json.dumps(report["summary"],indent=2),flush=True)


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",default=MODEL)
    p.add_argument("--device",default="cuda:0")
    p.add_argument("--dtype",choices=("float32","bfloat16"),default="bfloat16")
    p.add_argument("--mode",choices=("spectral","dense-distill","reference","scratch"),default="spectral")
    p.add_argument("--k",type=int,default=32)
    p.add_argument("--scope",choices=("mlp","attention","all"),default="mlp")
    p.add_argument("--layout",choices=("topk","columns"),default="columns")
    p.add_argument("--selection",choices=("activation","magnitude"),default="activation")
    p.add_argument("--codec",choices=("int8","bfloat16","float32"),default="int8")
    p.add_argument("--backend",choices=("auto","cuda","reference"),default="auto")
    p.add_argument("--activation-dtype",choices=("float32","bfloat16"),default="bfloat16")
    p.add_argument("--persistent",action="store_true")
    p.add_argument("--progressive-tol",type=float)
    p.add_argument("--nested",action="store_true")
    p.add_argument("--steps",type=int,default=500)
    p.add_argument("--train-windows",type=int,help="unique train windows; cycles deterministically if fewer than steps")
    p.add_argument("--calibration",type=int,default=16)
    p.add_argument("--lr",type=float,default=2e-4)
    p.add_argument("--temperature",type=float,default=2.)
    p.add_argument("--ce-weight",type=float,default=.2)
    p.add_argument("--hidden-weight",type=float,default=.1)
    p.add_argument("--scratch-size",choices=("tiny","smol"),default="tiny")
    p.add_argument("--corpus",choices=("wikitext","synthetic"),default="wikitext")
    p.add_argument("--suite",choices=("fast50","all"),default="all")
    p.add_argument("--limit",type=int,default=50)
    p.add_argument("--context",type=int,default=128)
    p.add_argument("--windows",type=int,default=50)
    p.add_argument("--prompts",type=int,default=5)
    p.add_argument("--prompt-tokens",type=int,default=64)
    p.add_argument("--tokens",type=int,default=64)
    p.add_argument("--repeats",type=int,default=2)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--eval-fold",type=int,default=None)
    p.add_argument("--profile-tokens",type=int,default=0)
    p.add_argument("--output",required=True)
    p.add_argument("--save-model")
    p.add_argument("--confirm")
    p.add_argument("--confirm-backend",choices=("auto","cuda","reference"))
    p.add_argument("--reference-checkpoint")
    return p


def main():
    p=parser();a=p.parse_args()
    if a.eval_fold is None:
        a.eval_fold=1 if a.confirm else 0
    if a.confirm and a.eval_fold<1:
        p.error("confirmation must use independent fold >=1")
    if not a.confirm and a.eval_fold!=0:
        p.error("use --confirm with a saved candidate for held-out confirmation")
    if a.train_windows is None:
        a.train_windows=a.steps
    if min(a.steps,a.calibration,a.eval_fold,a.profile_tokens,a.train_windows)<0 or min(a.lr,a.temperature)<=0 or min(a.hidden_weight,a.ce_weight)<0:
        p.error("invalid training parameters")
    if not 1<=a.limit<=50 or a.context<2 or min(a.windows,a.prompts,a.prompt_tokens,a.tokens,a.repeats)<1 or a.prompts>a.windows:
        p.error("invalid evaluation sizes")
    if a.steps and not a.train_windows:
        p.error("training requires nonempty windows")
    if a.mode=="scratch" and not a.confirm:
        if a.scope!="all" or a.layout!="columns" or a.steps<1 or a.persistent:
            p.error("scratch requires --scope all --layout columns, positive steps, no pretrained persistent adapter")
        a.selection="magnitude"
    if a.mode=="spectral" and a.selection=="activation" and a.calibration<1 and not a.confirm:
        p.error("activation selection needs calibration windows")
    if a.layout=="topk" and not a.confirm:
        a.activation_dtype="float32" # V0.8 control uses FP32 spectral arithmetic
    run(a)


if __name__=="__main__":
    main()
