"""Experiments E2-E10 on generated (and PrefLib) pools.

usage: python experiments/e_generated.py {validate,population,cap,fairness,failure,picef,cfdirect,dynamic} [--seeds N]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import CsvLog, preflib_instances  # noqa: E402

from kidney_exchange import (PK, PK_UNRELATED, US, Objective, enumerate_chains, enumerate_cycles,  # noqa: E402
                     generate_pool, load_preflib, validate)
from kidney_exchange.solvers import greedy, greedy_online, solve_exact, solve_ilp, solve_matching  # noqa: E402
from kidney_exchange.solvers.ilp import _chain_arcs, solve_ilp_enumerated_chains  # noqa: E402

POPS = {"US": US, "PK-unrelated": PK_UNRELATED, "PK": PK}


def match_stats(pool, sol):
    matched = np.zeros(pool.n, bool)
    for v in sol.matched_pairs():
        matched[v] = True
    hs = pool.highly_sensitised
    out = {"transplants": sol.n_transplants, "rate": sol.n_transplants / pool.n,
           "hs_n": int(hs.sum()), "hs_tx": int((matched & hs).sum())}
    for code, name in enumerate(("O", "A", "B", "AB")):
        sel = pool.patient_abo == code
        out[f"pat_{name}_n"] = int(sel.sum())
        out[f"pat_{name}_tx"] = int((matched & sel).sum())
    lens = [len(c) for c in sol.cycles]
    out.update({"c2": lens.count(2), "c3": lens.count(3), "c4p": sum(1 for x in lens if x >= 4),
                "chains": len(sol.chains), "chain_tx": sum(len(ch) - 1 for ch in sol.chains)})
    return out


# ------------------------------------------------------------------ E7 validation
def exp_validate(seeds):
    log = CsvLog("e7_validation.csv", fresh=True)
    for n in (64, 128, 256, 512):
        for _, path in [x for x in preflib_instances(n) if x[0] == n]:
            pool = load_preflib(path)
            sol = solve_exact(pool, 3)
            log.write(dict(source="PrefLib", n=n, seed=path.stem, density=pool.density,
                           outdeg=pool.A.sum(1).mean(), hs=pool.highly_sensitised.mean(),
                           pat_O=(pool.patient_abo == 0).mean(), don_O=(pool.donor_abo == 0).mean(),
                           rate=sol.n_transplants / n))
        for s in range(seeds):
            pool = generate_pool(n, 0, US, seed=10_000 + s)
            sol = solve_exact(pool, 3)
            log.write(dict(source="Ours (US)", n=n, seed=s, density=pool.density,
                           outdeg=pool.A.sum(1).mean(), hs=pool.highly_sensitised.mean(),
                           pat_O=(pool.patient_abo == 0).mean(), don_O=(pool.donor_abo == 0).mean(),
                           rate=sol.n_transplants / n))
        print("validate", n, flush=True)


# ------------------------------------------------------------------ E3 population
def exp_population(seeds):
    log = CsvLog("e3_population.csv", fresh=True)
    for n in (50, 100, 200, 400):
        for popname, pop in POPS.items():
            for s in range(seeds if n < 400 else max(5, seeds // 2)):
                pool = generate_pool(n, 0, pop, seed=s)
                m = max(1, round(0.05 * n))
                pool_c = generate_pool(n, m, pop, seed=s)  # same seed => same pairs? (not guaranteed) - separate scenario
                base = dict(pop=popname, n=n, seed=s, density=pool.density,
                            direct_compatible=pool.meta["share_compatible_pairs"],
                            abo_incompat=float((~__import__("kidney_exchange").ABO_COMPAT[pool.donor_abo, pool.patient_abo]).mean()))
                for scen, p, L, K, solver in (("L=2", pool, 2, 0, "matching"), ("L=3", pool, 3, 0, "exact"),
                                              ("L=3 + 5% NDD chains", pool_c, 3, 3, "exact")):
                    sol = solve_matching(p) if solver == "matching" else solve_exact(p, L, K)
                    validate(p, sol, L, K)
                    log.write(dict(base, scenario=scen, runtime=sol.runtime, **match_stats(p, sol)))
            print("population", n, popname, flush=True)


# ------------------------------------------------------------------ E2 cycle/chain caps
def exp_cap(seeds):
    log = CsvLog("e2_caps.csv", fresh=True)
    for n in (50, 100, 200):
        for s in range(seeds):
            pool = generate_pool(n, 0, PK, seed=100 + s)
            for L in (2, 3, 4, 5):
                if L == 5 and n > 100:
                    continue
                t = time.perf_counter()
                cyc = enumerate_cycles(pool.A, L)
                te = time.perf_counter() - t
                sol = solve_exact(pool, L, 0, cycles=cyc)
                validate(pool, sol, L)
                log.write(dict(kind="cycles", n=n, seed=s, L=L, K=0, n_cycles=len(cyc), t_enum=te,
                               runtime=sol.runtime + te, status=sol.status, **match_stats(pool, sol)))
            m = max(1, round(0.05 * n))
            poolc = generate_pool(n, m, PK, seed=100 + s)
            cyc = enumerate_cycles(poolc.A, 3)
            for K in (0, 1, 2, 3, 4, 6):
                sol = solve_exact(poolc, 3, K, cycles=cyc)
                validate(poolc, sol, 3, K)
                log.write(dict(kind="chains", n=n, seed=s, L=3, K=K, n_cycles=len(cyc), t_enum=0,
                               runtime=sol.runtime, status=sol.status, chain_vars=sol.meta["n_chain_vars"],
                               **match_stats(poolc, sol)))
        print("cap", n, flush=True)


# ------------------------------------------------------------------ E4 fairness
def exp_fairness(seeds):
    log = CsvLog("e4_fairness.csv", fresh=True)
    betas = (0, 0.25, 0.5, 1, 2, 4, 8, 1000)
    for s in range(seeds):
        pool = generate_pool(200, 10, PK, seed=200 + s)
        cyc = enumerate_cycles(pool.A, 3)
        for b in betas:
            sol = solve_exact(pool, 3, 3, Objective(beta=float(b)), cycles=cyc)
            validate(pool, sol, 3, 3)
            log.write(dict(seed=s, beta=b, runtime=sol.runtime, status=sol.status, **match_stats(pool, sol)))
        print("fairness seed", s, flush=True)


# ------------------------------------------------------------------ E5 failure-aware
def exp_failure(seeds):
    log = CsvLog("e5_failure.csv", fresh=True)
    rng = np.random.default_rng(7)
    for s in range(seeds):
        pool = generate_pool(200, 10, PK, seed=300 + s)
        cyc = enumerate_cycles(pool.A, 3)
        det = solve_exact(pool, 3, 3, Objective(), cycles=cyc)
        det2 = solve_exact(pool, 2, 3, Objective())
        for q in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5):
            p = 1 - q
            fa = solve_exact(pool, 3, 3, Objective(p_success=p), cycles=cyc) if q > 0 else det
            ev = Objective(p_success=p) if q > 0 else Objective()
            for plan_name, plan in (("deterministic (L=3)", det), ("deterministic (L=2)", det2), ("failure-aware (L=3)", fa)):
                exp_val = ev.evaluate(pool, plan.cycles, plan.chains)
                # Monte-Carlo check of the analytic expectation
                sims = []
                for _ in range(200):
                    tot = 0
                    for c in plan.cycles:
                        if (rng.random(len(c)) < p).all():
                            tot += len(c)
                    for ch in plan.chains:
                        ok = rng.random(len(ch) - 1) < p
                        tot += int(np.cumprod(ok).sum())
                    sims.append(tot)
                log.write(dict(seed=s, q=q, plan=plan_name, planned=plan.n_transplants, expected=exp_val,
                               simulated=float(np.mean(sims)), **{k: v for k, v in match_stats(pool, plan).items()
                                                                   if k in ("c2", "c3", "chains", "chain_tx")}))
        print("failure seed", s, flush=True)


# ------------------------------------------------------------------ E9 PICEF vs enumerated chains
def exp_picef(seeds):
    log = CsvLog("e9_picef.csv", fresh=True)
    for n in (50, 100, 200):
        for K in (2, 3, 4):
            for s in range(seeds):
                pool = generate_pool(n, max(1, round(0.1 * n)), PK, seed=400 + s)
                a = solve_exact(pool, 3, K)
                row = dict(n=n, K=K, seed=s, picef_vars=a.meta["n_chain_vars"], picef_time=a.runtime,
                           picef_obj=a.objective)
                n_chains = len(enumerate_chains(pool.A, pool.B, K)) if (K <= 3 or n <= 100) else -1
                row["enum_chains"] = n_chains
                if 0 <= n_chains <= 400_000:
                    b = solve_ilp_enumerated_chains(pool, 3, K, time_limit=300)
                    row.update(enum_time=b.runtime, enum_obj=b.objective)
                log.write(row)
            print("picef", n, K, flush=True)


# ------------------------------------------------------------------ E10 full CF vs price-and-fix
def exp_cfdirect(seeds, max_pairs=256):
    log = CsvLog("e10_cfdirect.csv", fresh=False)
    done = log.done_keys(["instance"])
    for n, path in preflib_instances(max_pairs):
        if n < 32 or (path.stem,) in done:
            continue
        pool = load_preflib(path)
        cyc = enumerate_cycles(pool.A, 3)
        a = solve_exact(pool, 3, cycles=cyc)
        b = solve_ilp(pool, 3, cycles=cyc, time_limit=900)
        log.write(dict(instance=path.stem, n=n, cycles=len(cyc), pf_time=a.runtime, pf_obj=a.objective,
                       cf_time=b.runtime, cf_obj=b.objective, cf_status=b.status))
        print("cfdirect", n, path.stem, round(a.runtime, 3), round(b.runtime, 3), flush=True)


# ------------------------------------------------------------------ E6 dynamic simulation
def simulate(policy_weeks, seed, weeks=156, lam=3.0, leave=0.005, solver="exact", pop=PK):
    rng = np.random.default_rng(seed)
    arrivals = rng.poisson(lam, size=weeks)
    total = int(arrivals.sum())
    uni = generate_pool(total, 0, pop, seed=50_000 + seed)
    arrive_week = np.repeat(np.arange(weeks), arrivals)
    status = np.zeros(total, np.int8)  # 0 not arrived/waiting, 1 transplanted, 2 left
    tx_week = np.full(total, -1)
    nxt = 0
    for wk in range(weeks):
        # departures among waiting pairs
        waiting = np.flatnonzero((arrive_week[:nxt] < wk) & (status[:nxt] == 0))
        gone = waiting[rng.random(waiting.size) < leave]
        status[gone] = 2
        nxt = int(np.searchsorted(arrive_week, wk, side="right"))
        if (wk + 1) % policy_weeks == 0:
            ids = np.flatnonzero(status[:nxt] == 0)
            if ids.size >= 2:
                sub = uni.subpool(ids)
                sol = solve_exact(sub, 3) if solver == "exact" else greedy_online(sub, 3)
                for v in sol.matched_pairs():
                    status[ids[v]] = 1
                    tx_week[ids[v]] = wk
    arrived = np.flatnonzero(arrive_week < weeks)
    tx = status == 1
    hs = uni.highly_sensitised
    waits = tx_week[tx] - arrive_week[tx]
    return {"arrived": int(arrived.size), "transplanted": int(tx.sum()), "left": int((status == 2).sum()),
            "waiting_end": int((status == 0).sum()), "mean_wait": float(waits.mean()) if waits.size else np.nan,
            "median_wait": float(np.median(waits)) if waits.size else np.nan,
            "hs_arrived": int(hs.sum()), "hs_tx": int((tx & hs).sum())}


def exp_dynamic(seeds):
    log = CsvLog("e6_dynamic.csv", fresh=True)
    for s in range(seeds):
        for policy in (1, 2, 4, 13):
            for solver in ("exact", "online-greedy"):
                r = simulate(policy, s, solver=solver)
                log.write(dict(seed=s, policy_weeks=policy, solver=solver, **r))
        print("dynamic seed", s, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("exp")
    ap.add_argument("--seeds", type=int, default=20)
    a = ap.parse_args()
    {"validate": exp_validate, "population": exp_population, "cap": exp_cap, "fairness": exp_fairness,
     "failure": exp_failure, "picef": exp_picef, "cfdirect": exp_cfdirect, "dynamic": exp_dynamic}[a.exp](a.seeds)
