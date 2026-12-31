"""A native 24-block spectral/delta student with a factorized tied vocabulary."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from .v11_delta import Block, Norm, DeltaSpectralLM, HybridCache, HybridOutput


def relations(hidden):
    """Dimension-independent token-pair geometry for cross-width distillation."""
    z = F.normalize(hidden.float(), dim=-1, eps=1e-6)
    return z @ z.transpose(-1, -2)


def tap_indices(layers):
    return tuple(sorted({(i * layers + 5) // 6 - 1 for i in range(1, 7)}))


class StudentLM(DeltaSpectralLM):
    def __init__(self, c, block_factory=Block):
        # Do not call DeltaSpectralLM.__init__: it allocates a dense vocab matrix.
        nn.Module.__init__(self)
        self.config = c
        self.embed = nn.Embedding(c.vocab_size, c.embedding_rank)
        self.lift = nn.Linear(c.embedding_rank, c.dim, bias=False)
        nn.init.normal_(self.embed.weight, std=.02)
        nn.init.normal_(self.lift.weight, std=1 / math.sqrt(c.embedding_rank))
        self.blocks = nn.ModuleList([block_factory(c, (i+1) % c.attention_every == 0 or i == c.layers-1)
                                     for i in range(c.layers)])
        self.norm = Norm(c.dim)
        self.activation_checkpointing = False

    def forward(self, input_ids, use_cache=False, past_key_values=None, logits_to_keep=0,
                return_relations=False, **kw):
        if input_ids.ndim != 2 or not input_ids.shape[1]:
            raise ValueError("nonempty [batch,time] IDs required")
        if past_key_values is not None and not use_cache:
            raise ValueError("past requires use_cache")
        position = 0 if past_key_values is None else past_key_values.position
        old = (None,) * len(self.blocks) if past_key_values is None else past_key_values.states
        if len(old) != len(self.blocks):
            raise ValueError("invalid cache layer count")
        x = self.lift(self.embed(input_ids))
        states, features = [], []
        taps = tap_indices(len(self.blocks)) if return_relations else ()
        for i, (block, cache) in enumerate(zip(self.blocks, old)):
            if self.training and self.activation_checkpointing and not use_cache:
                from torch.utils.checkpoint import checkpoint
                x = checkpoint(lambda z, layer=block: layer(z, None, position)[0], x, use_reentrant=False)
            else:
                x, state = block(x, cache, position)
                if use_cache:
                    states.append(state)
            if i in taps:
                features.append(relations(x[:, -logits_to_keep:] if logits_to_keep else x))
        if logits_to_keep:
            x = x[:, -logits_to_keep:]
        # Both factors are shared by input and output; no V x D reconstruction.
        latent = F.linear(self.norm(x), self.lift.weight.T)
        output = HybridOutput(F.linear(latent, self.embed.weight),
                              HybridCache(position+input_ids.shape[1], tuple(states)) if use_cache else None)
        return (output, torch.stack(features, dim=1)) if return_relations else output
