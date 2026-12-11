"""Bounded-length cycle and chain enumeration.

Canonical form: a cycle is reported once, rotated so that its *smallest* vertex
comes first. Restricting every search that starts at ``s`` to vertices ``> s``
therefore enumerates each directed cycle exactly once (proof in the report).

* ``L <= 3`` uses a vectorised kernel: for every start ``i`` the 3-cycles
  i -> j -> k -> i are the True entries of the sub-matrix
  ``A[out(i), in(i)]`` restricted to vertices > i.  Cost O(sum_i |out_i||in_i|)
  = O(n * Delta^2) bit operations, executed by numpy in C.
* ``L >= 4`` uses depth-first search with distance-to-start pruning:
  a partial path of k vertices ending in w is extended only if w can get back
  to the start in at most L - k further arcs (BFS on the reversed graph).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .graph import prune_to_cycles, tarjan_scc


@dataclass
class CycleSet:
    verts: np.ndarray  # (C, L) int32, padded with -1
    length: np.ndarray  # (C,) int8

    def __len__(self) -> int:
        return int(self.length.shape[0])

    def as_tuples(self) -> list:
        return [tuple(int(x) for x in row[: int(k)]) for row, k in zip(self.verts, self.length)]

    def counts(self) -> dict:
        u, c = np.unique(self.length, return_counts=True)
        return {int(a): int(b) for a, b in zip(u, c)}


def _empty(L: int) -> CycleSet:
    return CycleSet(np.zeros((0, L), np.int32), np.zeros(0, np.int8))


def enumerate_cycles(A: np.ndarray, L: int, prune: bool = True) -> CycleSet:
    """All simple directed cycles of length 2..L, each exactly once (smallest vertex first)."""
    if L < 2:
        return _empty(max(L, 2))
    A = prune_to_cycles(A) if prune else A.copy()
    np.fill_diagonal(A, False)
    if L <= 3:
        return _enumerate_upto3(A, L)
    return _enumerate_dfs(A, L)


def _enumerate_upto3(A: np.ndarray, L: int) -> CycleSet:
    n = A.shape[0]
    blocks_v, blocks_l = [], []
    # 2-cycles: i < j, i->j and j->i
    ii, jj = np.nonzero(np.triu(A & A.T, 1))
    if ii.size:
        v = np.full((ii.size, L), -1, np.int32)
        v[:, 0], v[:, 1] = ii, jj
        blocks_v.append(v)
        blocks_l.append(np.full(ii.size, 2, np.int8))
    if L >= 3:
        for i in range(n - 2):
            J = np.flatnonzero(A[i, i + 1:]) + i + 1  # i -> j
            if J.size == 0:
                continue
            K = np.flatnonzero(A[i + 1:, i]) + i + 1  # k -> i
            if K.size == 0:
                continue
            sub = A[np.ix_(J, K)]  # j -> k
            a, b = np.nonzero(sub)
            if a.size == 0:
                continue
            j, k = J[a], K[b]
            keep = j != k
            j, k = j[keep], k[keep]
            if j.size == 0:
                continue
            v = np.full((j.size, L), -1, np.int32)
            v[:, 0], v[:, 1], v[:, 2] = i, j, k
            blocks_v.append(v)
            blocks_l.append(np.full(j.size, 3, np.int8))
    if not blocks_v:
        return _empty(L)
    return CycleSet(np.concatenate(blocks_v), np.concatenate(blocks_l))


def _enumerate_dfs(A: np.ndarray, L: int) -> CycleSet:
    n = A.shape[0]
    out_lists = [np.flatnonzero(A[v]).tolist() for v in range(n)]
    found: list = []
    for s in range(n):
        allowed = np.zeros(n, bool)
        allowed[s + 1:] = True
        # distance from v back to s using only allowed vertices (reverse BFS)
        dist = np.full(n, L + 1, np.int64)
        frontier = np.zeros(n, bool)
        frontier[s] = True
        dist[s] = 0
        seen = frontier.copy()
        for d in range(1, L):
            prev = A[:, frontier].any(axis=1) & allowed & ~seen
            if not prev.any():
                break
            dist[prev] = d
            seen |= prev
            frontier = prev
        dist_l = dist.tolist()
        A_s = A[:, s]
        path = [s]
        on_path = {s}
        stack = [iter(out_lists[s])]
        while stack:
            extended = False
            for w in stack[-1]:
                if w <= s or w in on_path:
                    continue
                k = len(path) + 1  # vertices on the path after adding w
                # k-1 arcs are used; closing the cycle needs dist(w -> s) more, and the total must be <= L.
                # dist ignores the path's own vertices, so it is a lower bound and the pruning is safe.
                if dist_l[w] > L - (k - 1):
                    continue
                if A_s[w] and k >= 2:
                    found.append(tuple(path) + (w,))
                if k < L:
                    path.append(w)
                    on_path.add(w)
                    stack.append(iter(out_lists[w]))
                    extended = True
                    break
            if not extended:
                stack.pop()
                last = path.pop()
                if last != s:
                    on_path.discard(last)
    if not found:
        return _empty(L)
    verts = np.full((len(found), L), -1, np.int32)
    length = np.zeros(len(found), np.int8)
    for r, c in enumerate(found):
        verts[r, : len(c)] = c
        length[r] = len(c)
    return CycleSet(verts, length)


def enumerate_chains(A: np.ndarray, B: np.ndarray, K: int) -> list:
    """All chains NDD -> v1 -> ... -> vk with 1 <= k <= K (used for small instances / cross-checks).

    The number of chains grows like m * Delta^K, which is exactly why the production
    solver uses the position-indexed chain formulation instead.
    """
    chains = []
    out_lists = [np.flatnonzero(A[v]).tolist() for v in range(A.shape[0])]
    for a in range(B.shape[0]):
        for v1 in np.flatnonzero(B[a]).tolist():
            stack = [(v1, [v1])]
            while stack:
                v, path = stack.pop()
                chains.append((a, *path))
                if len(path) < K:
                    for w in out_lists[v]:
                        if w not in path:
                            stack.append((w, path + [w]))
    return chains
