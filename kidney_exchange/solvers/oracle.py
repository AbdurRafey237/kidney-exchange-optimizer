"""Exponential exact oracle (bitmask dynamic programming) for testing only.

f(S) = best weight using only the vertices in S.  Let v = lowest vertex of S:
either v is left out, f(S \\ {v}), or v is covered by some exchange X with
v in X subset S, giving w(X) + f(S \\ X).  Memoised over subsets: O(2^N * |X|).
Completely independent of the enumeration code and the ILP, so agreement on
hundreds of random instances is strong evidence that both are correct.
"""
from __future__ import annotations

from functools import lru_cache
from itertools import permutations

import numpy as np

from ..model import Pool
from ..objective import MAX_TRANSPLANTS, Objective


def brute_force_cycles(A: np.ndarray, L: int) -> list:
    """All simple cycles of length 2..L by checking every ordered tuple (canonical: min first)."""
    n = A.shape[0]
    out = []
    for k in range(2, L + 1):
        for tup in permutations(range(n), k):
            if tup[0] != min(tup):
                continue
            if all(A[tup[i], tup[(i + 1) % k]] for i in range(k)):
                out.append(tup)
    return out


def brute_force_chains(A: np.ndarray, B: np.ndarray, K: int) -> list:
    n = A.shape[0]
    out = []
    for a in range(B.shape[0]):
        for k in range(1, K + 1):
            for tup in permutations(range(n), k):
                if B[a, tup[0]] and all(A[tup[i], tup[i + 1]] for i in range(k - 1)):
                    out.append((a, *tup))
    return out


def oracle_optimum(pool: Pool, L: int, K: int = 0, obj: Objective = MAX_TRANSPLANTS) -> float:
    n, m = pool.n, pool.m
    assert n + m <= 22, "oracle is exponential"
    exchanges = []
    for c in brute_force_cycles(pool.A, L):
        mask = 0
        for v in c:
            mask |= 1 << v
        exchanges.append((mask, obj.evaluate(pool, [c], [])))
    if K > 0:
        for ch in brute_force_chains(pool.A, pool.B, K):
            mask = 1 << (n + ch[0])
            for v in ch[1:]:
                mask |= 1 << v
            exchanges.append((mask, obj.evaluate(pool, [], [ch])))
    by_low: dict = {}
    for mask, w in exchanges:
        low = (mask & -mask).bit_length() - 1
        by_low.setdefault(low, []).append((mask, w))

    @lru_cache(maxsize=None)
    def f(S: int) -> float:
        if S == 0:
            return 0.0
        v = (S & -S).bit_length() - 1
        best = f(S & ~(1 << v))
        for mask, w in by_low.get(v, []):
            if mask & S == mask:
                val = w + f(S & ~mask)
                if val > best:
                    best = val
        return best

    # exchanges whose lowest bit is v: every exchange containing v has min vertex <= v;
    # those with min < v were already considered when that min was the lowest bit.
    return f((1 << (n + m)) - 1)
