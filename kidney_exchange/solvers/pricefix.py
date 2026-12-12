"""Exact solver: column generation + reduced-cost fixing ("price-and-fix").

Motivation (measured, see report): handing the full cycle formulation to HiGHS
takes ~8 minutes on a 512-pair PrefLib pool because it has 555,738 columns.
Yet the optimum uses only ~150 cycles. We therefore never give the solver all
columns:

1. Column generation on the LP relaxation.  The restricted master LP contains a
   small subset of cycles plus every PICEF chain arc. Its dual prices pi_v >= 0
   (one per pair) give every cycle a reduced cost
           rc_c = w_c - sum_{v in c} pi_v.
   Pricing is a single vectorised pass over the enumerated cycles; the most
   positive columns are added until no cycle has rc_c > 0. The LP value z_LP is
   then the full LP optimum and a valid upper bound.

2. Integer incumbent.  A MIP over the (small) master columns gives z_inc.

3. Reduced-cost fixing (exactness certificate).  For every integer solution x and
   every column c it uses, LP duality gives
           w.x  <=  z_LP + rc_c        (all rc <= 0 at the LP optimum).
   So a column with z_LP + rc_c < z_target cannot appear in any solution of
   value >= z_target, where z_target = z_inc + 1 for integer-valued objectives
   (z_inc otherwise). Every such column is discarded *with proof*. A final MIP
   over the survivors returns a provably optimal solution - usually the
   survivors are just the master columns and the MIP is tiny.
"""
from __future__ import annotations

import time

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

from ..enumerate import CycleSet, enumerate_cycles
from ..model import Pool, Solution
from ..objective import MAX_TRANSPLANTS, Objective
from .greedy import greedy
from .ilp import _chain_arcs, solve_ilp

#: smallest time slice handed to a MIP once the deadline is near (HiGHS returns nothing at 0 s)
_MIN_MIP_SECONDS = 0.5


def _cap_columns(verts: np.ndarray, n_rows: int) -> sparse.csc_matrix:
    mask = verts >= 0
    r = verts[mask].astype(np.int64)
    c = np.broadcast_to(np.arange(verts.shape[0])[:, None], verts.shape)[mask].astype(np.int64)
    return sparse.csc_matrix((np.ones(r.size), (r, c)), shape=(n_rows, verts.shape[0]))


def _chain_block(pool: Pool, arcs: np.ndarray, K: int):
    """Capacity rows (n+m) and flow rows for the PICEF chain-arc columns."""
    n, m = pool.n, pool.m
    Y = arcs.shape[0]
    if Y == 0:
        return sparse.csc_matrix((n + m, 0)), sparse.csc_matrix((0, 0)), 0
    r = [arcs[:, 1]]
    c = [np.arange(Y)]
    first = arcs[:, 2] == 1
    r.append(n + arcs[first, 0]); c.append(np.flatnonzero(first))
    rr, cc = np.concatenate(r), np.concatenate(c)
    cap = sparse.csc_matrix((np.ones(rr.size), (rr, cc)), shape=(n + m, Y))
    pos = arcs[:, 2]
    in_key = arcs[:, 1] * K + pos
    out_mask = pos >= 2
    out_key = arcs[out_mask, 0] * K + (pos[out_mask] - 1)
    keys = np.unique(out_key)
    lookup = np.full(n * K + K + 1, -1, np.int64)
    lookup[keys] = np.arange(keys.size)
    r_in = lookup[in_key]
    sel = r_in >= 0
    fr = np.concatenate([r_in[sel], lookup[out_key]])
    fc = np.concatenate([np.flatnonzero(sel), np.flatnonzero(out_mask)])
    fv = np.concatenate([np.ones(sel.sum()), -np.ones(out_mask.sum())])
    flow = sparse.csc_matrix((fv, (fr, fc)), shape=(keys.size, Y))
    return cap, flow, keys.size


def _reduced_costs(w: np.ndarray, verts: np.ndarray, pi_pad: np.ndarray) -> np.ndarray:
    """rc_c = w_c - sum of dual prices of the cycle's vertices (column-wise to save memory)."""
    rc = w.copy()
    for t in range(verts.shape[1]):
        rc -= pi_pad[verts[:, t]]
    return rc


def solve_exact(pool: Pool, L: int = 3, K: int = 0, obj: Objective = MAX_TRANSPLANTS,
                cycles: CycleSet | None = None, time_limit: float | None = None,
                cols_per_iter: int | None = None, verbose: bool = False) -> Solution:
    t0 = time.perf_counter()
    deadline = None if time_limit is None else t0 + float(time_limit)

    def _left():
        # soft budget: enumeration cannot be interrupted, so each MIP still gets a short slice
        if deadline is None:
            return None
        return max(_MIN_MIP_SECONDS, deadline - time.perf_counter())

    n, m = pool.n, pool.m
    cyc = cycles if cycles is not None else enumerate_cycles(pool.A, L)
    t_enum = time.perf_counter() - t0
    C = len(cyc)
    w_cyc = obj.cycle_weights(pool, cyc)
    vw = obj.vertex_weights(pool)
    arcs = _chain_arcs(pool, K)
    Y = arcs.shape[0]
    w_arc = vw[arcs[:, 1]] * (obj.p_success ** arcs[:, 2].astype(float) if obj.p_success < 1 else 1.0) if Y else np.zeros(0)
    cap_y, flow_y, n_flow = _chain_block(pool, arcs, K)
    integral = bool(np.allclose(w_cyc, np.round(w_cyc)) and np.allclose(w_arc, np.round(w_arc)))
    n_rows = n + m
    if cols_per_iter is None:
        cols_per_iter = 2000

    # ------------------------------------------------ 1. column generation (LP)
    in_master = np.zeros(C, bool)
    if C:
        # seed: for every start vertex, its first cycle of each length (cheap, diverse, O(n) columns)
        key = cyc.verts[:, 0].astype(np.int64) * 8 + cyc.length
        _, first_pos = np.unique(key, return_index=True)
        in_master[first_pos] = True
    pi_pad = np.zeros(n + 1)
    iters, z_lp, lp_time = 0, 0.0, 0.0
    res = None
    cg_complete = True  # False => z_lp is NOT a valid upper bound (pricing was cut short)
    while True:
        iters += 1
        idx = np.flatnonzero(in_master)
        A_cap = sparse.hstack([_cap_columns(cyc.verts[idx], n_rows), cap_y], format="csc")
        c = -np.concatenate([w_cyc[idx], w_arc])
        if n_flow:
            A_flow = sparse.hstack([sparse.csc_matrix((n_flow, idx.size)), flow_y], format="csc")
            A_ub = sparse.vstack([A_cap, -A_flow], format="csc")
            b_ub = np.concatenate([np.ones(n_rows), np.zeros(n_flow)])
        else:
            A_ub, b_ub = A_cap, np.ones(n_rows)
        tl = time.perf_counter()
        if A_ub.shape[1] == 0:
            z_lp = 0.0
            break
        lp_opts = {} if deadline is None else {"time_limit": max(0.05, deadline - time.perf_counter())}
        res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=(0, None), method="highs", options=lp_opts)
        lp_time += time.perf_counter() - tl
        if res.status == 1 and deadline is not None:
            # LP cut off by the deadline: no valid duals, so stop pricing and go to the MIP/greedy
            cg_complete = False
            break
        if res.status != 0:
            raise RuntimeError(f"LP failed: {res.message}")
        z_lp = -res.fun
        pi = -res.ineqlin.marginals[:n]  # dual prices of "pair receives at most once"
        pi_pad[:n] = np.maximum(pi, 0)
        if C == 0:
            break
        rc = _reduced_costs(w_cyc, cyc.verts, pi_pad)
        cand = np.flatnonzero((rc > 1e-9) & ~in_master)
        if verbose:
            print(f"  CG iter {iters}: master={idx.size} z_LP={z_lp:.4f} new={cand.size}")
        if cand.size == 0:
            break
        if deadline is not None and time.perf_counter() >= deadline:
            cg_complete = False
            break
        if cand.size > cols_per_iter:
            cand = cand[np.argpartition(-rc[cand], cols_per_iter)[:cols_per_iter]]
        in_master[cand] = True
    t_cg = time.perf_counter() - t0 - t_enum
    rc_cyc = _reduced_costs(w_cyc, cyc.verts, pi_pad) if C else np.zeros(0)
    rc_arc = -res.lower.marginals[idx.size if C else 0:] if (cg_complete and res is not None and Y) else np.zeros(Y)

    # ------------------------------------------------ 2. incumbent from LP-tight master columns
    # Any solution worth z_LP may only use columns with rc = 0 (see step 3), so the master
    # columns with rc ~ 0 are the natural place to look. The LP optimum is heavily degenerate,
    # so its support alone is not enough, but these few thousand columns nearly always are.
    tol = 1e-7
    goal = np.floor(z_lp + tol) if integral else z_lp
    # without a finished pricing loop the reduced costs prove nothing, so search all master columns
    tight = in_master & (rc_cyc >= -1e-9) if cg_complete else in_master.copy()
    master = CycleSet(cyc.verts[tight], cyc.length[tight])
    inc = solve_ilp(pool, L, K, obj, cycles=master, time_limit=_left())
    phase = "lp-tight-master"
    used_fallback = False
    if inc.status != "optimal":
        # the MIP was cut off (or failed): never return an empty plan when a feasible one is cheap
        fb = greedy(pool, L, K, obj, cycles=CycleSet(cyc.verts[in_master], cyc.length[in_master]))
        if inc.status == "failed" or fb.objective > inc.objective + 1e-9:
            inc, used_fallback = fb, True
    z_inc = inc.objective

    # ------------------------------------------------ 3. reduced-cost fixing (only if needed)
    target = z_inc + 1 if integral else z_inc + tol
    keep_cyc = (z_lp + rc_cyc) >= target - tol
    keep_arc = (z_lp + rc_arc) >= target - tol
    # z_inc reaching the full LP bound proves optimality, however the incumbent was found
    proven_by_bound = cg_complete and (z_inc >= goal - tol or z_lp < target - tol)
    survivors = int(keep_cyc.sum())
    final = inc
    status = "optimal" if proven_by_bound else "time_limit"
    if cg_complete and not proven_by_bound:
        phase = "reduced-cost-fixing"
        sel = keep_cyc | tight
        sub = CycleSet(cyc.verts[sel], cyc.length[sel])
        cand_sol = solve_ilp(pool, L, K, obj, cycles=sub, time_limit=_left())
        if cand_sol.objective > final.objective + 1e-9:
            final = cand_sol
        # optimal here <=> globally optimal (all other columns are provably useless)
        if cand_sol.status == "optimal":
            status = "optimal"
        else:  # keep HiGHS's own status when no time limit was set (a genuine solver problem)
            hit_limit = deadline is not None and cand_sol.status in ("time_limit", "failed")
            status = "time_limit" if hit_limit else cand_sol.status
    extra = int((keep_cyc & ~tight).sum())
    runtime = time.perf_counter() - t0
    bound = final.objective if status == "optimal" else (z_lp if cg_complete else None)
    meta = {
        "n_cycles": C, "n_chain_vars": Y, "cg_iters": iters, "master_cols": int(in_master.sum()),
        "z_lp": z_lp, "z_master_ip": z_inc, "tight_cols": int(tight.sum()), "phase": phase, "survivors": survivors, "survivors_outside_master": extra,
        "proven_by_lp_bound": bool(proven_by_bound),
        "cg_complete": cg_complete, "greedy_fallback": used_fallback, "t_enum": t_enum, "t_cg": t_cg, "t_lp": lp_time,
        "fixed_fraction": 1 - survivors / max(1, C), "arc_survivors": int(keep_arc.sum()),
    }
    return Solution(final.cycles, final.chains, final.objective, "price-and-fix", runtime, status, bound, meta)
