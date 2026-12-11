"""Fast heuristics: scarcity-aware greedy packing + local search.

Greedy
------
Sort candidate cycles by (weight desc, scarcity asc) and accept each cycle whose
vertices are all still free. ``scarcity`` = total degree of the cycle's vertices:
among equally valuable cycles we spend the hard-to-match patients first, because
easy patients will find other partners later.

Guarantee: any greedy-by-weight packing of sets of size <= L is an
L-approximation for weighted set packing (each optimal set intersects some
earlier-chosen set of no smaller weight, and every chosen set can block at most
L disjoint optimal sets). Hence greedy >= OPT / 3 for L = 3. In practice it is
far better; the gap is certified by the upper bounds in ``bounds.py``.

Local search ("1-out, 2-in")
----------------------------
Repeatedly try to remove one chosen cycle and insert one or two disjoint cycles
that use only its vertices and currently unmatched vertices, if the total weight
strictly increases. Every move raises the objective, which is bounded, so the
search terminates.

Chains (if any NDDs) are added afterwards by extending each NDD greedily
towards the free patient with the fewest alternative donors.
"""
from __future__ import annotations

import time

import numpy as np

from ..enumerate import CycleSet, enumerate_cycles
from ..model import Pool, Solution
from ..objective import MAX_TRANSPLANTS, Objective


def _order(pool: Pool, cyc: CycleSet, w: np.ndarray) -> np.ndarray:
    deg = np.append(pool.A.sum(0) + pool.A.sum(1), 0).astype(np.int32)  # padding index -1 -> 0
    scarcity = np.zeros(len(cyc), np.int32)
    for t in range(cyc.verts.shape[1]):  # column-wise: avoids a (C, L) temporary
        scarcity += deg[cyc.verts[:, t]]
    return np.lexsort((scarcity, -w))  # primary: -w (desc weight), secondary: scarcity asc


def _greedy_chains(pool: Pool, free: np.ndarray, K: int, obj: Objective) -> list:
    chains = []
    if K <= 0 or pool.m == 0:
        return chains
    indeg = pool.A.sum(0) + pool.B.sum(0)
    vw = obj.vertex_weights(pool)
    for a in np.argsort(pool.B.sum(1)):  # most constrained NDD first
        cand = np.flatnonzero(pool.B[a] & free)
        if cand.size == 0:
            continue
        chain = [int(a)]
        cur_row = pool.B[a]
        for _ in range(K):
            cand = np.flatnonzero(cur_row & free)
            if cand.size == 0:
                break
            # prefer high weight, then scarce (low in-degree) patients
            best = cand[np.lexsort((indeg[cand], -vw[cand]))[0]]
            chain.append(int(best))
            free[best] = False
            cur_row = pool.A[best]
        chains.append(tuple(chain))
    return chains


def greedy(pool: Pool, L: int = 3, K: int = 0, obj: Objective = MAX_TRANSPLANTS,
           cycles: CycleSet | None = None, local_search: bool = False, max_candidates: int = 400,
           priority: np.ndarray | None = None) -> Solution:
    """Greedy packing; ``priority`` (higher first) overrides the default weight/scarcity order."""
    t0 = time.perf_counter()
    cyc = cycles if cycles is not None else enumerate_cycles(pool.A, L)
    C = len(cyc)
    w = obj.cycle_weights(pool, cyc)
    if priority is not None and C:
        order = np.lexsort((-w, -priority))
    else:
        order = _order(pool, cyc, w) if C else np.zeros(0, np.int64)
    n = pool.n
    owner = np.full(n, -1, np.int64)
    verts = cyc.verts
    lens = cyc.length
    chosen = []
    # main greedy loop (python loop over sorted cycles, O(C * L))
    owner_l = owner  # numpy view for vectorised checks inside local search
    for ci in order.tolist():
        k = int(lens[ci])
        row = verts[ci]
        ok = True
        for t in range(k):
            if owner_l[row[t]] != -1:
                ok = False
                break
        if ok:
            owner_l[row[:k]] = ci
            chosen.append(ci)
    moves = 0
    if local_search and C:
        chosen, moves = _local_search(pool, cyc, w, owner, set(chosen), max_candidates)
        chosen = list(chosen)
    free = owner == -1
    chains = _greedy_chains(pool, free, K, obj)
    cycles_sel = [tuple(int(v) for v in verts[ci, : int(lens[ci])]) for ci in chosen]
    method = "greedy+ls" if local_search else "greedy"
    return Solution(cycles_sel, chains, obj.evaluate(pool, cycles_sel, chains), method,
                    time.perf_counter() - t0, "heuristic", None, {"n_cycles": C, "ls_moves": moves})


def _inverted_index(cyc: CycleSet, n: int):
    # counting sort by vertex id (O(C L) time, int32 storage)
    mask = cyc.verts >= 0
    v = cyc.verts[mask]
    c = np.broadcast_to(np.arange(len(cyc), dtype=np.int32)[:, None], cyc.verts.shape)[mask]
    counts = np.bincount(v, minlength=n)
    indptr = np.zeros(n + 1, np.int64)
    np.cumsum(counts, out=indptr[1:])
    order = np.argsort(v, kind="stable").astype(np.int64, copy=False)
    members = c[order]
    del order
    return indptr, members


def _local_search(pool: Pool, cyc: CycleSet, w: np.ndarray, owner: np.ndarray, chosen: set,
                  max_candidates: int):
    n = pool.n
    indptr, members = _inverted_index(cyc, n)
    verts = cyc.verts
    vpad = np.append(np.zeros(n, bool), True)  # helper: index -1 maps to "ok"
    moves = 0
    improved = True
    while improved:
        improved = False
        for c in sorted(chosen, key=lambda x: w[x]):
            if c not in chosen:
                continue
            cv = verts[c][verts[c] >= 0]
            # candidate cycles touching c's vertices
            cand = np.unique(np.concatenate([members[indptr[v]:indptr[v + 1]] for v in cv]))
            cand = cand[cand != c]
            if cand.size == 0:
                continue
            # usable = every vertex is free or belongs to c
            usable_v = (owner == -1) | (owner == c)
            vpad[:n] = usable_v
            ok = vpad[verts[cand]].all(axis=1)
            cand = cand[ok]
            if cand.size == 0:
                continue
            cand = cand[np.argsort(-w[cand], kind="stable")][:max_candidates]
            best_gain, best_set = 1e-9, None
            # single replacement
            if w[cand[0]] - w[c] > best_gain:
                best_gain, best_set = w[cand[0]] - w[c], (int(cand[0]),)
            # pair replacement (two disjoint cycles)
            cw = w[cand]
            cvs = [set(verts[x][verts[x] >= 0].tolist()) for x in cand]
            for a in range(cand.size):
                if cw[a] + cw[0] - w[c] <= best_gain:
                    break  # sorted: no later pair can beat best_gain
                for b in range(a + 1, cand.size):
                    gain = cw[a] + cw[b] - w[c]
                    if gain <= best_gain:
                        break
                    if cvs[a].isdisjoint(cvs[b]):
                        best_gain, best_set = gain, (int(cand[a]), int(cand[b]))
                        break
            if best_set is not None:
                owner[owner == c] = -1
                chosen.discard(c)
                for x in best_set:
                    owner[verts[x][verts[x] >= 0]] = x
                    chosen.add(x)
                moves += 1
                improved = True
        # restore maximality: add any cycle whose vertices are all free
        free_pad = np.append(owner == -1, True)
        allfree = np.flatnonzero(free_pad[verts].all(axis=1))
        for x in allfree[np.argsort(-w[allfree], kind="stable")]:
            vv = verts[x][verts[x] >= 0]
            if (owner[vv] == -1).all():
                owner[vv] = x
                chosen.add(int(x))
                improved = True
                moves += 1
    return chosen, moves


def greedy_online(pool: Pool, L: int = 3, obj: Objective = MAX_TRANSPLANTS) -> Solution:
    """Enumeration-free greedy for L <= 3 (memory O(n^2) bits, no cycle list).

    Visit patients from scarcest (lowest degree) to most popular. For a free
    patient v, look for the best 3-cycle v -> j -> k -> v among free pairs as the
    True cells of the sub-matrix A[out(v), in(v)] (vectorised), falling back to a
    2-cycle. Time O(sum_v |out(v)| |in(v)|) = O(n Delta^2) bit operations.
    """
    assert L <= 3
    t0 = time.perf_counter()
    A = pool.A
    n = pool.n
    deg = (A.sum(0) + A.sum(1)).astype(float)
    vw = obj.vertex_weights(pool)
    free = np.ones(n, bool)
    cycles = []
    for v in np.argsort(deg, kind="stable"):
        if not free[v]:
            continue
        outs = np.flatnonzero(A[v] & free)
        if outs.size == 0:
            continue
        ins = np.flatnonzero(A[:, v] & free)
        if ins.size == 0:
            continue
        best, best_key = None, None
        if L >= 3:
            sub = A[np.ix_(outs, ins)] & (outs[:, None] != ins[None, :])
            a, b = np.nonzero(sub)
            if a.size:
                j, k = outs[a], ins[b]
                gain = vw[v] + vw[j] + vw[k]
                score = deg[j] + deg[k]
                pick = np.lexsort((score, -gain))[0]
                best, best_key = (int(v), int(j[pick]), int(k[pick])), gain[pick]
        both = np.intersect1d(outs, ins, assume_unique=True)
        if both.size:
            gain2 = vw[v] + vw[both]
            pick = np.lexsort((deg[both], -gain2))[0]
            if best is None or gain2[pick] > best_key:
                best = (int(v), int(both[pick]))
        if best is not None:
            free[list(best)] = False
            cycles.append(best)
    return Solution(cycles, [], obj.evaluate(pool, cycles, []), "greedy-online", time.perf_counter() - t0,
                    "heuristic", None, {})
