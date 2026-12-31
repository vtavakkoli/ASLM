"""Generate with the trained ASLM-376M checkpoint; no Qwen teacher weights loaded."""
import argparse
import torch
from .v17_config import StudentSpec, TEACHER, REVISION, student_counts, BUDGET
from .v17_model import StudentLM


def load_student(checkpoint, device, dtype):
    payload=torch.load(checkpoint,map_location="cpu",weights_only=True)
    from .v17_campaign import architecture_model, architecture_counts
    c,m=architecture_model(payload["config"])
    if architecture_counts(c)["trainable_parameters"]>BUDGET or payload["revision"]!=REVISION:
        raise ValueError("unexpected ASLM-376M checkpoint")
    m.load_state_dict(payload["state"],strict=True)
    del payload
    return m.to(device=device,dtype=dtype).eval()


@torch.inference_mode()
def complete(model,tok,prompt,tokens,device):
    ids=tok.encode(prompt,add_special_tokens=False)
    if not ids:raise ValueError("prompt tokenizes to empty sequence")
    x=torch.tensor([ids],device=device,dtype=torch.long)
    result=model(x,use_cache=True,logits_to_keep=1)
    output=[]
    for i in range(tokens):
        t=result.logits[:,-1].argmax(-1,keepdim=True)
        ti=int(t.item())
        if ti==tok.eos_token_id:break
        output.append(ti)
        if i+1<tokens:result=model(t,use_cache=True,past_key_values=result.past_key_values,logits_to_keep=1)
    return tok.decode(output,skip_special_tokens=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--prompt",required=True)
    p.add_argument("--tokens",type=int,default=128)
    p.add_argument("--device",default="cuda:0")
    p.add_argument("--dtype",choices=("auto","bfloat16","float32"),default="auto")
    a=p.parse_args()
    from transformers import AutoTokenizer
    d=torch.device(a.device)
    if a.tokens<1:raise ValueError("positive token limit required")
    if a.dtype=="auto":
        a.dtype="bfloat16" if d.type=="cuda" and torch.cuda.get_device_capability(d)[0]>=8 and torch.cuda.is_bf16_supported() else "float32"
    m=load_student(a.checkpoint,a.device,getattr(torch,a.dtype))
    tok=AutoTokenizer.from_pretrained(TEACHER,revision=REVISION,trust_remote_code=False)
    print(a.prompt+complete(m,tok,a.prompt,a.tokens,a.device))


if __name__=="__main__":
    main()
