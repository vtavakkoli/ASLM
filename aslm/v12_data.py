"""Train an independent byte-level BPE tokenizer and prepare disjoint token windows."""
import argparse
import hashlib
from itertools import islice
import json
from pathlib import Path
import math
import numpy as np


def sha256_file(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):h.update(chunk)
    return h.hexdigest()


def documents(source,seed,files=()):
    if files:
        for file in files:
            with Path(file).open(encoding="utf-8") as f:
                for line in f:
                    if line.strip():yield line.rstrip("\n")
    else:
        from .v10_data import texts
        yield from texts(source,"train",seed)


def train_tokenizer(iterator,size):
    from tokenizers import Tokenizer,models,trainers,pre_tokenizers,decoders
    from transformers import PreTrainedTokenizerFast
    t=Tokenizer(models.BPE(unk_token="<unk>"))
    t.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False)
    t.decoder=decoders.ByteLevel()
    trainer=trainers.BpeTrainer(vocab_size=size,min_frequency=2,
        special_tokens=["<pad>","<bos>","<eos>","<unk>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),show_progress=True)
    t.train_from_iterator(iterator,trainer=trainer)
    return PreTrainedTokenizerFast(tokenizer_object=t,pad_token="<pad>",bos_token="<bos>",
                                   eos_token="<eos>",unk_token="<unk>",model_max_length=1_000_000)


def pack(tokenizer,source,rows,context,output):
    output=Path(output)
    a=np.lib.format.open_memmap(output,mode="w+",dtype=np.int32,shape=(rows,context+1))
    pending=[];n=0;stream=iter(source)
    width=context+1
    while n<rows:
        docs=list(islice(stream,128))
        if not docs:raise RuntimeError(f"Corpus exhausted at {n}/{rows} windows; provide more training text")
        for ids in tokenizer(docs,add_special_tokens=False,return_attention_mask=False)["input_ids"]:
            pending.extend(ids);pending.append(tokenizer.eos_token_id)
        count=min(len(pending)//width,rows-n)
        if count:
            a[n:n+count]=np.asarray(pending[:count*width],dtype=np.int32).reshape(count,width)
            del pending[:count*width];n+=count
            if n==rows or n//4096!=(n-count)//4096:print(f"Training windows {n:,}/{rows:,}",flush=True)
    a.flush();del a


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",choices=("wikitext103","synthetic"),default="wikitext103")
    p.add_argument("--train-file",nargs="+",help="local UTF-8 training text files, one document per line")
    p.add_argument("--tokenizer-docs",type=int,default=200000)
    p.add_argument("--vocab-size",type=int,default=65536)
    p.add_argument("--tokens",type=int,required=True,help="at least this many predictable training tokens")
    p.add_argument("--context",type=int,default=256);p.add_argument("--seed",type=int,default=1729)
    p.add_argument("--output",required=True)
    a=p.parse_args()
    if min(a.tokens,a.context,a.tokenizer_docs)<1 or a.vocab_size<260:p.error("invalid data/tokenizer budget")
    root=Path(a.output);root.mkdir(parents=True,exist_ok=False)
    stream=lambda:documents(a.source,a.seed,a.train_file)
    tok=train_tokenizer(islice(stream(),a.tokenizer_docs),a.vocab_size)
    tok.save_pretrained(root/"tokenizer")
    rows=math.ceil(a.tokens/a.context)
    pack(tok,stream(),rows,a.context,root/"train.npy")
    meta={"version":"0.12","corpus":"local-text" if a.train_file else a.source,
          "data_seed":a.seed,"vocab_size":len(tok),"requested_vocab_size":a.vocab_size,
          "context":a.context,"rows":rows,"available_training_tokens":rows*a.context,
          "train_data_sha256":sha256_file(root/"train.npy"),
          "tokenizer_sha256":sha256_file(root/"tokenizer"/"tokenizer.json"),
          "tokenizer_training_documents_limit":a.tokenizer_docs}
    (root/"metadata.json").write_text(json.dumps(meta,indent=2))
    print(json.dumps(meta,indent=2),flush=True)


if __name__=="__main__":main()
