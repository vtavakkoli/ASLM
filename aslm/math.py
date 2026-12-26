"""Dependency-free reference helpers."""
import math


def dct_rows(n):
    if n < 1:
        raise ValueError("n must be positive")
    return [[math.sqrt((1 if u == 0 else 2) / n) *
             math.cos(math.pi * (i + .5) * u / n)
             for i in range(n)] for u in range(n)]


def tiers(k, max_k):
    if not 1 <= k <= max_k:
        raise ValueError("invalid tiers")
    result = [k]
    while result[-1] < max_k:
        result.append(min(max_k, result[-1] * 2))
    return result


def accepted_prefix(proposed, predicted):
    count = 0
    for a, b in zip(proposed, predicted):
        if a != b:
            break
        count += 1
    return count
