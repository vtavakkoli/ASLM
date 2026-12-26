"""Greedy and multi-token speculative generation within the same ASLM target."""
from dataclasses import dataclass
import torch
from .math import accepted_prefix
from .model import crop_cache


@dataclass
class DecodeResult:
    tokens: list
    calls: int
    proposed: int = 0
    accepted: int = 0


@torch.inference_mode()
def generate(model, prompt, tokens, width=1, eos=None, confidence=0.0):
    if prompt.ndim != 2 or prompt.shape[0] != 1 or tokens < 0 or width < 1:
        raise ValueError("batch-one prompt, nonnegative tokens and positive width required")
    if prompt.shape[1] + tokens > model.cfg.context:
        raise ValueError("generation exceeds context")
    if tokens == 0:
        return DecodeResult([], 0)
    logits, hidden, cache = model(prompt, last_only=True)
    calls, proposed, accepted = 1, 0, 0
    result = []
    while len(result) < tokens:
        anchor = int(logits[0, -1].argmax().item())
        block = [anchor]
        remaining = tokens - len(result)
        if anchor != eos and width > 1 and remaining > 1:
            future = model.future_logits(hidden[:, -1:])
            if future:
                stack = torch.stack([f[0, 0] for f in future[:min(width, remaining)-1]])
                probs, ids = stack.softmax(-1).max(-1)
                for prob, tok in zip(probs.tolist(), ids.tolist()):
                    if prob < confidence:
                        break
                    block.append(tok)
                    if tok == eos:
                        break
        if len(block) == 1 and (anchor == eos or remaining == 1):
            result.append(anchor)
            break
        ids = torch.tensor([block], device=prompt.device)
        trial, h, trial_cache = model(ids, cache)
        calls += 1
        guesses = block[1:]
        good = 1 + accepted_prefix(guesses, trial[0, :-1].argmax(-1).tolist())
        proposed += len(guesses)
        accepted += good - 1
        result.extend(block[:good])
        if eos in block[:good] or len(result) == tokens:
            break
        p = cache[0][0].shape[-2]
        cache = trial_cache if good == len(block) else crop_cache(trial_cache, p+good)
        logits, hidden = trial[:, good-1:good], h[:, good-1:good]
    return DecodeResult(result, calls, proposed, accepted)
