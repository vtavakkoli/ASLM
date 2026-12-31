"""Numerically stable grouped teacher-distribution KD and relational KD."""
import torch
from torch.nn import functional as F


def grouped_logp(logits, ids, temperature):
    """Selected token probabilities + one complementary vocabulary bucket.

    This is KL on an explicit coarsened distribution, not a renormalized
    top-k distribution masquerading as full-vocabulary distillation.
    """
    if temperature <= 0 or not 0 < ids.shape[-1] < logits.shape[-1]:
        raise ValueError("positive temperature and 0 < top-k < vocabulary required")
    z = logits.float() / temperature
    norm = torch.logsumexp(z, dim=-1, keepdim=True)
    top = z.gather(-1, ids.long()) - norm
    tail = torch.logsumexp(z.scatter(-1, ids.long(), -torch.inf), dim=-1, keepdim=True) - norm
    return torch.cat((top, tail), dim=-1)


@torch.no_grad()
def teacher_groups(logits, topk, temperature):
    ids = logits.topk(topk, dim=-1).indices
    return ids.to(torch.int32), grouped_logp(logits, ids, temperature)


def kd_loss(logits, target_ids, target_logp, temperature):
    student = grouped_logp(logits, target_ids, temperature)
    return (target_logp.exp() * (target_logp - student)).sum(-1).mean() * temperature**2


def losses(logits, labels, features, target_ids, target_logp, target_features,
           temperature, weights):
    hard = F.cross_entropy(logits.float().flatten(0, -2), labels.flatten())
    soft = kd_loss(logits, target_ids, target_logp, temperature)
    relational = F.mse_loss(features.float(), target_features.float())
    return weights[0]*hard + weights[1]*soft + weights[2]*relational, (hard, soft, relational)
