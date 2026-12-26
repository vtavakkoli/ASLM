"""Disjoint calibration/training and held-out language/task evaluation."""
from itertools import islice
import random
import torch
from .fast50 import selected, options_for


def corpus_text(source,split,seed):
    if source=="synthetic":
        # Explicit test-only fixture. Separate RNG/domain for held-out text.
        rng=random.Random(seed+(0 if split=="train" else 100000))
        topics=("physics","gardening","history","oceanography","music","botany")
        for i in range(100000):
            yield f"{split.capitalize()} passage {i}. A researcher studies {rng.choice(topics)} and records {rng.randrange(10000)} observations. They explain the evidence carefully."
        return
    from datasets import load_dataset
    data=load_dataset("Salesforce/wikitext","wikitext-2-raw-v1",split=split,streaming=True)
    if split=="train":
        data=data.shuffle(buffer_size=512,seed=seed)
    for row in data:
        if row["text"].strip():
            yield row["text"]


def windows(tokenizer,source,split,count,context,seed,device,skip=0):
    if count==0:
        return []
    tokens=[]; out=[]
    eos=tokenizer.eos_token_id
    for text in corpus_text(source,split,seed):
        tokens.extend(tokenizer(text,add_special_tokens=False).input_ids)
        if eos is not None:
            tokens.append(eos)
        while len(tokens)>=context:
            if skip:
                skip-=1
                del tokens[:context]
                continue
            out.append(torch.tensor([tokens[:context]],device=device,dtype=torch.long))
            del tokens[:context]
            if len(out)==count:
                return out
    raise RuntimeError(f"Insufficient corpus for {count} disjoint {split} windows")


def fast_tasks(limit):
    from .fast50 import cases
    all_cases=cases()
    index={(cat,q,a):i for i,(cat,q,a) in enumerate(all_cases)}
    for cat,q,answer in selected(limit):
        choices,label=options_for(cat,q,answer,index[(cat,q,answer)])
        yield {"category":cat,"prompt":q+"\nAnswer:","choices":choices,"label":label}


def external_tasks(name,limit,seed,fold=0):
    from datasets import load_dataset
    if name=="arc_easy":
        ds=load_dataset("allenai/ai2_arc","ARC-Easy",split="test")
    elif name=="hellaswag":
        ds=load_dataset("Rowan/hellaswag",split="validation")
    else:
        raise ValueError("unknown task")
    order=list(range(len(ds)))
    random.Random(seed).shuffle(order)
    n=0
    skip=fold*limit
    for i in order:
        row=ds[i]
        if name=="arc_easy":
            choices=row["choices"]["text"]
            labels=row["choices"]["label"]
            if row["answerKey"] not in labels or len(choices)<2:
                continue
            label=labels.index(row["answerKey"])
            prompt=row["question"].strip()+"\nAnswer:"
        else:
            choices=row["endings"]
            label=int(row["label"])
            prompt=row["ctx"].strip()
            if not 0<=label<len(choices):
                continue
        if skip:
            skip-=1
            continue
        yield {"category":name,"prompt":prompt,"choices":choices,"label":label}
        n+=1
        if n==limit:
            return
    raise RuntimeError(f"Insufficient valid examples for {name}")


def prepare_tasks(tokenizer, suite, limit, seed, device, max_context, fold=0):
    sources={"fast50_content":list(fast_tasks(limit))}
    if suite=="all":
        for name in ("arc_easy","hellaswag"):
            sources[name]=list(external_tasks(name,limit,seed,fold))
    batches={}
    for name,rows in sources.items():
        items=[]
        for row in rows:
            p=tokenizer(row["prompt"],add_special_tokens=False).input_ids
            if not p:
                raise ValueError("empty prompt")
            choices=[tokenizer(" "+x.strip(),add_special_tokens=False).input_ids for x in row["choices"]]
            if any(not c or len(c)>=max_context for c in choices):
                raise ValueError("empty/overlong continuation; increase --context")
            keep=max_context-max(len(c) for c in choices)
            p=p[-keep:]
            items.append((row["category"],torch.tensor([p],device=device),choices,row["label"]))
        batches[name]=items
    return batches
