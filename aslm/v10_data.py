"""Token-budgeted WikiText-103 streaming; CPU-resident packed windows."""
import hashlib
from itertools import islice
import torch


def texts(source,split,seed):
    if source=="synthetic":
        from .v08_data import corpus_text
        yield from corpus_text("synthetic",split,seed)
        return
    from datasets import load_dataset
    data=load_dataset("Salesforce/wikitext","wikitext-103-raw-v1",split=split,streaming=True)
    if split=="train":
        data=data.shuffle(buffer_size=4096,seed=seed)
    for row in data:
        if row["text"].strip():
            yield row["text"]


def packed_windows(tokenizer,source,split,count,width,seed,skip=0):
    """Fixed disjoint windows; no cycling, no train/test mixing.
    Tokenize in batches and store only int32 IDs on the host.
    """
    if count<=0 or width<2 or skip<0:
        raise ValueError("invalid window settings")
    out=torch.empty((count,width),dtype=torch.int32)
    pending=[];n=0;stream=iter(texts(source,split,seed))
    while n<count:
        batch=list(islice(stream,128))
        if not batch:
            raise RuntimeError(f"Corpus exhausted after {n}/{count} {split} windows")
        rows=tokenizer(batch,add_special_tokens=False,return_attention_mask=False)["input_ids"]
        for ids in rows:
            pending.extend(ids)
            if tokenizer.eos_token_id is not None:
                pending.append(tokenizer.eos_token_id)
        available=len(pending)//width
        if not available:
            continue
        take=min(skip,available)
        skip-=take;available-=take
        pos=take*width
        used=min(available,count-n)
        if used:
            vals=torch.tensor(pending[pos:pos+used*width],dtype=torch.int32).reshape(used,width)
            out[n:n+used]=vals
            n+=used;pos+=used*width
        pending=pending[pos:]
        if n==count or n//4096!=(n-used)//4096:
            print(f"{split} windows {n}/{count}",flush=True)
    return out


def digest(t):
    return hashlib.sha256(t.numpy().tobytes()).hexdigest()
