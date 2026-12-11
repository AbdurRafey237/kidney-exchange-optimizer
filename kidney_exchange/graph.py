"""Graph utilities: CSR adjacency, Tarjan SCC (iterative), BFS distances, pruning.

Why SCCs? An arc (u, v) can lie on a directed cycle only if u and v are in the same
strongly connected component. Removing inter-component arcs shrinks the search
space for cycle enumeration before any exponential work starts.
"""
from __future__ import annotations

import numpy as np


def to_csr(A: np.ndarray):
    """Dense bool adjacency -> (indptr, indices) CSR arrays (neighbours sorted)."""
    rows, cols = np.nonzero(A)
    indptr = np.zeros(A.shape[0] + 1, dtype=np.int64)
    np.add.at(indptr, rows + 1, 1)
    np.cumsum(indptr, out=indptr)
    return indptr, cols.astype(np.int64)


def tarjan_scc(A: np.ndarray) -> np.ndarray:
    """Strongly connected components with Tarjan's algorithm, iterative (no recursion limit).

    Returns ``label[v]`` (component id). Runs in O(V + E).
    """
    n = A.shape[0]
    indptr, indices = to_csr(A)
    indptr = indptr.tolist()
    indices = indices.tolist()
    index = [-1] * n
    low = [0] * n
    on_stack = [False] * n
    label = [-1] * n
    stack: list[int] = []
    counter = 0
    comp = 0
    for root in range(n):
        if index[root] != -1:
            continue
        # call stack holds (vertex, next-neighbour pointer)
        call = [(root, indptr[root])]
        index[root] = low[root] = counter
        counter += 1
        stack.append(root)
        on_stack[root] = True
        while call:
            v, ptr = call[-1]
            end = indptr[v + 1]
            descended = False
            while ptr < end:
                w = indices[ptr]
                ptr += 1
                if index[w] == -1:
                    call[-1] = (v, ptr)
                    index[w] = low[w] = counter
                    counter += 1
                    stack.append(w)
                    on_stack[w] = True
                    call.append((w, indptr[w]))
                    descended = True
                    break
                elif on_stack[w]:
                    if index[w] < low[v]:
                        low[v] = index[w]
            if descended:
                continue
            # v finished
            call.pop()
            if call:
                u = call[-1][0]
                if low[v] < low[u]:
                    low[u] = low[v]
            if low[v] == index[v]:
                while True:
                    w = stack.pop()
                    on_stack[w] = False
                    label[w] = comp
                    if w == v:
                        break
                comp += 1
    return np.asarray(label, dtype=np.int64)


def prune_to_cycles(A: np.ndarray, labels: np.ndarray | None = None) -> np.ndarray:
    """Keep only arcs inside a strongly connected component (the only arcs that can be on a cycle)."""
    if labels is None:
        labels = tarjan_scc(A)
    return A & (labels[:, None] == labels[None, :])


def bfs_dist_from_sources(A: np.ndarray, sources_mask: np.ndarray, max_depth: int) -> np.ndarray:
    """Hop distance from any source (frontier-based, vectorised); inf beyond ``max_depth``."""
    n = A.shape[0]
    dist = np.full(n, np.inf)
    frontier = sources_mask.copy()
    dist[frontier] = 0
    seen = frontier.copy()
    for d in range(1, max_depth + 1):
        if not frontier.any():
            break
        nxt = A[frontier].any(axis=0) & ~seen
        dist[nxt] = d
        seen |= nxt
        frontier = nxt
    return dist
