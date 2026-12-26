"""Document-disjoint corpus splits and compact token streams."""
import argparse
from array import array
import hashlib
import json
from pathlib import Path
import sys


def split_for(text):
    bucket = int(hashlib.sha256(text.strip().encode()).hexdigest()[:16], 16) % 100
    return "train" if bucket < 90 else ("val" if bucket < 95 else "test")


def synthetic():
    for i in range(10_000_000):
        yield (f"Story {i}. The little robot found {i % 37} blue stones. "
               f"It shared them with its friend and went home. The end.")


def prepare(args):
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "meta.json").exists():
        raise FileExistsError("dataset already prepared; choose a fresh output directory")
    if args.tokenizer:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.tokenizer)
        if tok.eos_token_id is None:
            raise ValueError("tokenizer must have an EOS")
        eos, vocab = tok.eos_token_id, len(tok)
        encode = lambda t: tok.encode(t, add_special_tokens=False)
    else:
        eos, vocab = 256, 258
        encode = lambda t: list(t.encode("utf-8"))
    if args.synthetic:
        docs = synthetic()
    elif args.input:
        # One nonempty line = one document. Use JSONL or HF for structured corpora.
        docs = (line.strip() for line in Path(args.input).open(encoding="utf-8") if line.strip())
    else:
        from datasets import load_dataset
        source = load_dataset(args.dataset, split=args.split, streaming=True)
        docs = (row[args.text_field] for row in source)
    budgets = dict(train=args.train_tokens, val=args.val_tokens, test=args.test_tokens)
    if min(budgets.values()) < 2:
        raise ValueError("all budgets must be at least two tokens")
    counts = dict.fromkeys(budgets, 0)
    n_docs = dict.fromkeys(budgets, 0)
    seen = set()
    hashes = {s: hashlib.sha256() for s in budgets}
    handles = {s: (out / (s + ".bin.tmp")).open("wb") for s in budgets}
    try:
        for i, text in enumerate(docs):
            if not isinstance(text, str) or not text.strip():
                continue
            digest = hashlib.sha256(text.strip().encode()).digest()
            if digest in seen:
                continue
            s = split_for(text)
            if counts[s] >= budgets[s]:
                continue
            seen.add(digest)
            ids = encode(text) + [eos]
            ids = ids[:budgets[s] - counts[s]]
            if min(ids, default=0) < 0 or max(ids, default=0) >= vocab:
                raise ValueError("out-of-vocabulary token")
            a = array("I", ids)
            if sys.byteorder != "little":
                a.byteswap()
            a.tofile(handles[s])
            counts[s] += len(ids)
            n_docs[s] += 1
            hashes[s].update(digest)
            if (i + 1) % 1000 == 0:
                print("Corpus", counts, flush=True)
            if all(counts[s] >= budgets[s] for s in budgets):
                break
    finally:
        for f in handles.values():
            f.close()
    if any(v < 2 for v in counts.values()):
        raise RuntimeError(f"insufficient corpus: {counts}")
    for s in counts:
        (out / (s + ".bin.tmp")).replace(out / (s + ".bin"))
    meta = {"source": "synthetic" if args.synthetic else str(args.input or args.dataset),
            "source_split": args.split if args.dataset else None,
            "tokenizer": args.tokenizer or "utf8-byte-v1", "vocab_size": vocab, "eos_id": eos,
            "tokens": counts, "documents": n_docs, "document_hashes": {s: h.hexdigest() for s,h in hashes.items()},
            "split_policy": "sha256(document.strip()) modulo 100, 90/5/5, exact dedup"}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--synthetic", action="store_true")
    source.add_argument("--input")
    source.add_argument("--dataset")
    p.add_argument("--split", default="train")
    p.add_argument("--text-field", default="text")
    p.add_argument("--tokenizer", help="optional Hugging Face tokenizer")
    p.add_argument("--output", required=True)
    p.add_argument("--train-tokens", type=int, default=1_000_000)
    p.add_argument("--val-tokens", type=int, default=50_000)
    p.add_argument("--test-tokens", type=int, default=50_000)
    prepare(p.parse_args())


if __name__ == "__main__":
    main()
