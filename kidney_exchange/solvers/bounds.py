"""The two polynomial problems that sandwich the NP-hard one.

    OPT(L = 2)   <=   OPT(L = 3)   <=   OPT(L = infinity)
    (matching)        (NP-hard)         (cycle cover)

* L = 2 - every exchange is a 2-cycle, i.e. an edge of the undirected "mutual
  compatibility" graph, so the problem is maximum-weight matching in a general
  graph: Edmonds' blossom algorithm, O(V^3). This is also a feasible solution
  (lower bound) for every L >= 2.
* L = infinity - any set of vertex-disjoint cycles is a permutation in which
  unmatched pairs map to themselves (self-loop, weight 0). Maximum-weight cycle
  cover is therefore an assignment problem: Hungarian / Jonker-Volgenant,
  O(V^3). NDDs are handled by giving every pair a zero-weight arc back to every
  NDD, which turns chains into cycles. The value is an upper bound for every L
  and certifies the quality of heuristic solutions in polynomial time.
"""
from __future__ import annotations

import time

import networkx as nx
import numpy as np
from scipy.optimize import linear_sum_assignment

from ..enumerate import enumerate_cycles
from ..graph import prune_to_cycles
from ..model import Pool, Solution
from ..objective import MAX_TRANSPLANTS, Objective


def solve_matching(pool: Pool, obj: Objective = MAX_TRANSPLANTS) -> Solution:
    """Exact optimum when only 2-way swaps are allowed (Edmonds' blossom algorithm)."""
    t0 = time.perf_counter()
    vw = obj.vertex_weights(pool)
    p2 = obj.p_success ** 2 if obj.p_success < 1 else 1.0
    ii, jj = np.nonzero(np.triu(pool.A & pool.A.T, 1))
    G = nx.Graph()
    G.add_weighted_edges_from(zip(ii.tolist(), jj.tolist(), ((vw[ii] + vw[jj]) * p2).tolist()))
    M = nx.max_weight_matching(G, maxcardinality=False)
    cycles = [tuple(sorted((int(a), int(b)))) for a, b in M]
    return Solution(cycles, [], obj.evaluate(pool, cycles, []), "matching(L=2)",
                    time.perf_counter() - t0, "optimal(L=2)", None, {"edges": int(ii.size)})


def cycle_cover_bound(pool: Pool, obj: Objective = MAX_TRANSPLANTS, K: int = 0) -> Solution:
    """Maximum-weight cycle cover with unbounded cycle (and chain) length.

    Only valid as an upper bound for additive objectives without failure
    discounting (count, fairness weights).
    """
    assert obj.p_success >= 1.0, "cycle-cover bound is defined for non-discounted objectives"
    t0 = time.perf_counter()
    n, m = pool.n, pool.m if K > 0 else 0
    vw = obj.vertex_weights(pool)
    N = n + m
    NEG = -1e6
    W = np.full((N, N), NEG)
    # pair -> pair arcs that can lie on a cycle; with NDDs every arc may lie on a chain
    Ap = pool.A if m else prune_to_cycles(pool.A)
    r, c = np.nonzero(Ap)
    W[r, c] = vw[c]
    if m:
        a, j = np.nonzero(pool.B)
        W[n + a, j] = vw[j]
        W[:n, n:] = 0.0  # chain may end at any pair (donor gives to the deceased-donor list)
    np.fill_diagonal(W, 0.0)  # self-loop = not matched
    rows, cols = linear_sum_assignment(W, maximize=True)
    val = float(W[rows, cols].sum())
    covered = int(((rows != cols) & (cols < n)).sum())
    return Solution([], [], val, "cycle-cover(L=inf)", time.perf_counter() - t0, "bound", val,
                    {"covered": covered})


def lp_bound(pool: Pool, L: int = 3, K: int = 0, obj: Objective = MAX_TRANSPLANTS, cycles=None) -> Solution:
    """LP relaxation of the cycle/PICEF formulation (tighter, but needs cycle enumeration)."""
    from .ilp import solve_ilp

    return solve_ilp(pool, L, K, obj, cycles=cycles, lp_relaxation=True)


def cycle_count(pool: Pool, L: int) -> dict:
    return enumerate_cycles(pool.A, L).counts()
