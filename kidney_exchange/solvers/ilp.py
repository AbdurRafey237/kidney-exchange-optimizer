"""Exact solver: cycle formulation for cycles + position-indexed formulation for chains.

    max  sum_c w_c z_c + sum_{(i,j,k)} w_jk y_ijk
    s.t. sum_{c ni v} z_c + sum_{i,k} y_ivk            <= 1     every pair v      (receive once)
         sum_j y_aj1                                   <= 1     every NDD a       (donate once)
         sum_j y_jik - sum_j y_ij(k+1)                 >= 0     pair i, k<K       (donate only after receiving)
         z, y binary

* Cycle formulation (Roth-Sonmez-Unver 2007, Abraham-Blum-Sandholm 2007): one
  variable per feasible cycle. Its LP relaxation is the tightest known for this
  problem, so branch-and-bound usually closes at the root.
* PICEF (Dickerson-Manlove-Plaut-Sandholm-Trimble 2016): chains are not
  enumerated (that would cost m * Delta^K variables); instead each arc gets a copy
  per chain position it can occupy. Position pruning uses BFS distance from the
  NDDs: arc (i, j) may sit at position k only if i can be reached in k-1 arcs.

Solved with the HiGHS branch-and-cut solver (via scipy.optimize.milp).
"""
from __future__ import annotations

import time

import numpy as np
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, milp

from ..enumerate import CycleSet, enumerate_chains, enumerate_cycles
from ..graph import bfs_dist_from_sources
from ..model import Pool, Solution
from ..objective import MAX_TRANSPLANTS, Objective


def _chain_arcs(pool: Pool, K: int):
    """Position-indexed chain arcs: list of (src_kind, src, dst, position) as arrays.

    position-1 arcs leave NDDs; position k >= 2 arcs leave pairs that are reachable
    from an NDD by exactly k-1 or fewer arcs (BFS lower bound => safe pruning).
    """
    n, m = pool.n, pool.m
    if K <= 0 or m == 0:
        return np.zeros((0, 3), np.int64)
    a, j = np.nonzero(pool.B)
    arcs = [np.stack([a, j, np.ones_like(a)], 1)]
    first = pool.B.any(axis=0)  # pairs that can be the first recipient
    # dist[i] = minimum chain position at which patient i can receive (1 = directly from an NDD)
    dist = bfs_dist_from_sources(pool.A, first, K - 1) + 1
    src, dst = np.nonzero(pool.A)
    for k in range(2, K + 1):
        ok = dist[src] <= k - 1
        s, d = src[ok], dst[ok]
        arcs.append(np.stack([s, d, np.full_like(s, k)], 1))
    return np.concatenate(arcs)


def build_model(pool: Pool, cyc: CycleSet, K: int, obj: Objective):
    n, m = pool.n, pool.m
    C = len(cyc)
    vw = obj.vertex_weights(pool)
    w_cyc = obj.cycle_weights(pool, cyc)
    arcs = _chain_arcs(pool, K)
    Y = arcs.shape[0]
    w_arc = np.zeros(0)
    if Y:
        w_arc = vw[arcs[:, 1]] * (obj.p_success ** arcs[:, 2].astype(float) if obj.p_success < 1 else 1.0)

    # --- capacity rows: pairs 0..n-1, NDDs n..n+m-1
    rows, cols = [], []
    if C:
        mask = cyc.verts >= 0
        r = cyc.verts[mask]
        c = np.broadcast_to(np.arange(C)[:, None], cyc.verts.shape)[mask]
        rows.append(r.astype(np.int64)); cols.append(c.astype(np.int64))
    if Y:
        rows.append(arcs[:, 1]); cols.append(C + np.arange(Y))  # receiving pair
        first = arcs[:, 2] == 1
        rows.append(n + arcs[first, 0]); cols.append(C + np.flatnonzero(first))  # NDD donates once
    nv = C + Y
    if rows:
        rr, cc = np.concatenate(rows), np.concatenate(cols)
        cap = sparse.csr_matrix((np.ones(rr.size), (rr, cc)), shape=(n + m, nv))
    else:
        cap = sparse.csr_matrix((n + m, nv))
    constraints = [LinearConstraint(cap, -np.inf, 1.0)]

    # --- flow rows: for pair i and position k in 1..K-1: in(i,k) - out(i,k+1) >= 0
    if Y and K >= 2:
        pos = arcs[:, 2]
        # inflow of pair j at position k (any arc type), outflow of pair i at position k+1 (pair arcs)
        in_key = arcs[:, 1] * K + pos  # (i, k)
        out_mask = pos >= 2
        out_key = arcs[out_mask, 0] * K + (pos[out_mask] - 1)
        keys = np.unique(out_key)  # only rows where some outflow exists
        lookup = np.full(n * K + K + 1, -1, np.int64)
        lookup[keys] = np.arange(keys.size)
        r_in = lookup[in_key]
        sel_in = r_in >= 0
        r_out = lookup[out_key]
        fr = np.concatenate([r_in[sel_in], r_out])
        fc = np.concatenate([C + np.flatnonzero(sel_in), C + np.flatnonzero(out_mask)])
        fv = np.concatenate([np.ones(sel_in.sum()), -np.ones(out_mask.sum())])
        flow = sparse.csr_matrix((fv, (fr, fc)), shape=(keys.size, nv))
        constraints.append(LinearConstraint(flow, 0.0, np.inf))
    w = np.concatenate([w_cyc, w_arc])
    return w, constraints, arcs


def _decode(pool: Pool, cyc: CycleSet, arcs: np.ndarray, x: np.ndarray):
    C = len(cyc)
    chosen = np.flatnonzero(x[:C] > 0.5)
    cycles = [tuple(int(v) for v in cyc.verts[i, : int(cyc.length[i])]) for i in chosen]
    chains = []
    if arcs.shape[0]:
        sel = arcs[x[C:] > 0.5]
        nxt = {(int(s), int(k)): int(d) for s, d, k in sel if k >= 2}
        for a, j, k in sel:
            if k != 1:
                continue
            chain = [int(a), int(j)]
            pos = 2
            while (chain[-1], pos) in nxt:
                chain.append(nxt[(chain[-1], pos)])
                pos += 1
            chains.append(tuple(chain))
    return cycles, chains


def solve_ilp(pool: Pool, L: int = 3, K: int = 0, obj: Objective = MAX_TRANSPLANTS,
              cycles: CycleSet | None = None, time_limit: float | None = None,
              mip_gap: float = 1e-6, lp_relaxation: bool = False, verbose: bool = False) -> Solution:
    t0 = time.perf_counter()
    cyc = cycles if cycles is not None else enumerate_cycles(pool.A, L)
    t_enum = time.perf_counter() - t0
    w, constraints, arcs = build_model(pool, cyc, K, obj)
    nv = w.size
    t_build = time.perf_counter() - t0 - t_enum
    if nv == 0:
        return Solution([], [], 0.0, "ilp", time.perf_counter() - t0, "optimal", 0.0,
                        {"n_cycles": 0, "n_chain_vars": 0, "t_enum": t_enum})
    options = {"disp": verbose, "mip_rel_gap": mip_gap, "presolve": True}
    if time_limit is not None:
        options["time_limit"] = float(time_limit)
    res = milp(c=-w, constraints=constraints, bounds=Bounds(0, 1),
               integrality=np.zeros(nv) if lp_relaxation else np.ones(nv), options=options)
    runtime = time.perf_counter() - t0
    meta = {"n_cycles": len(cyc), "n_chain_vars": int(arcs.shape[0]), "n_vars": int(nv),
            "t_enum": t_enum, "t_build": t_build, "t_solve": runtime - t_enum - t_build,
            "highs_status": int(res.status), "highs_message": res.message}
    if res.x is None:
        return Solution([], [], 0.0, "ilp", runtime, "failed", None, meta)
    if lp_relaxation:
        return Solution([], [], float(-res.fun), "lp", runtime, "lp", float(-res.fun), meta)
    cycles_sel, chains_sel = _decode(pool, cyc, arcs, res.x)
    bound = getattr(res, "mip_dual_bound", None)
    bound = float(-bound) if bound is not None and np.isfinite(bound) else None
    status = "optimal" if res.status == 0 else ("time_limit" if res.status == 1 else f"status{res.status}")
    meta["nodes"] = int(getattr(res, "mip_node_count", 0) or 0)
    objective = obj.evaluate(pool, cycles_sel, chains_sel)
    if status == "optimal":
        bound = max(objective, bound if bound is not None else objective)
    return Solution(cycles_sel, chains_sel, objective, "ilp", runtime, status, bound, meta)


def solve_ilp_enumerated_chains(pool: Pool, L: int, K: int, obj: Objective = MAX_TRANSPLANTS,
                                time_limit: float | None = None) -> Solution:
    """Alternative design: chains enumerated explicitly as columns (for comparison with PICEF)."""
    t0 = time.perf_counter()
    cyc = enumerate_cycles(pool.A, L)
    chains = enumerate_chains(pool.A, pool.B, K)
    n, m, C, H = pool.n, pool.m, len(cyc), len(chains)
    w = np.concatenate([obj.cycle_weights(pool, cyc), np.array([obj.chain_weight(pool, ch) for ch in chains])])
    rows, cols = [], []
    mask = cyc.verts >= 0
    rows.append(cyc.verts[mask].astype(np.int64))
    cols.append(np.broadcast_to(np.arange(C)[:, None], cyc.verts.shape)[mask].astype(np.int64))
    for h, ch in enumerate(chains):
        rows.append(np.array([n + ch[0], *ch[1:]], np.int64))
        cols.append(np.full(len(ch), C + h, np.int64))
    rr, cc = np.concatenate(rows), np.concatenate(cols)
    cap = sparse.csr_matrix((np.ones(rr.size), (rr, cc)), shape=(n + m, C + H))
    opts = {"disp": False, "mip_rel_gap": 1e-6}
    if time_limit:
        opts["time_limit"] = time_limit
    res = milp(c=-w, constraints=[LinearConstraint(cap, -np.inf, 1)], bounds=Bounds(0, 1),
               integrality=np.ones(C + H), options=opts)
    x = res.x
    cyc_sel = [tuple(int(v) for v in cyc.verts[i, : int(cyc.length[i])]) for i in np.flatnonzero(x[:C] > 0.5)]
    ch_sel = [chains[h] for h in np.flatnonzero(x[C:] > 0.5)]
    return Solution(cyc_sel, ch_sel, obj.evaluate(pool, cyc_sel, ch_sel), "ilp-enum-chains",
                    time.perf_counter() - t0, "optimal" if res.status == 0 else f"status{res.status}",
                    meta={"n_cycles": C, "n_chains": H})
