"""Command-line interface.

Examples
--------
python -m kidney_exchange solve --generate 200 --ndds 10 --pop PK --L 3 --K 3
python -m kidney_exchange solve --preflib data/preflib_small/00036-00000171.wmd --method all
python -m kidney_exchange solve --generate 300 --pop PK --beta 2 --p-success 0.8 --json plan.json
python -m kidney_exchange demo
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time

from . import (ABO, POPULATIONS, Objective, cycle_cover_bound, generate_pool, greedy, load_preflib, solve_exact,
               solve_ilp, solve_matching, validate)
from .solvers import greedy_online

METHODS = ("exact", "greedy", "ls", "online", "matching", "cf")


def _pool(args):
    if args.preflib:
        return load_preflib(args.preflib)
    return generate_pool(args.generate, args.ndds, POPULATIONS[args.pop], seed=args.seed)


def _run(method, pool, args, obj):
    if method == "exact":
        return solve_exact(pool, args.L, args.K, obj, time_limit=args.time_limit)
    if method == "greedy":
        return greedy(pool, args.L, args.K, obj)
    if method == "ls":
        return greedy(pool, args.L, args.K, obj, local_search=True)
    if method == "online":
        return greedy_online(pool, min(args.L, 3), obj)
    if method == "matching":
        return solve_matching(pool, obj)
    if method == "cf":
        return solve_ilp(pool, args.L, args.K, obj, time_limit=args.time_limit)
    raise ValueError(method)


def _check_args(ap, args):
    """Reject inputs that would crash or silently give a meaningless plan."""
    if args.generate is not None and args.generate < 1:
        ap.error("--generate must be at least 1 pair")
    if args.ndds < 0:
        ap.error("--ndds cannot be negative")
    if args.L < 2:
        ap.error("--L must be at least 2 (an exchange needs two pairs)")
    if args.K < 0:
        ap.error("--K cannot be negative (use 0 to disable chains)")
    if not all(math.isfinite(x) for x in (args.p_success, args.beta, args.time_limit or 1.0)):
        ap.error("--p-success, --beta and --time-limit must be finite numbers")
    if not 0 < args.p_success <= 1:
        ap.error("--p-success must be in (0, 1]")
    if args.beta < 0:
        ap.error("--beta cannot be negative (it is a bonus for highly sensitised patients)")
    if args.time_limit is not None and args.time_limit <= 0:
        ap.error("--time-limit must be positive")


def _abo(code) -> str:
    return ABO[code] if 0 <= code < len(ABO) else "?"  # -1 = unknown blood group


def cmd_solve(args):
    pool = _pool(args)
    obj = Objective(beta=args.beta, p_success=args.p_success)
    print(f"Pool {pool.name}: {pool.describe()}")
    print(f"Objective: {obj.name}; cycles <= {args.L}, chains <= {args.K}")
    methods = METHODS[:-1] if args.method == "all" else (args.method,)
    best = None
    for meth in methods:
        sol = _run(meth, pool, args, obj)
        validate(pool, sol, 2 if meth == "matching" else args.L, 0 if meth in ("online", "matching") else args.K)
        s = sol.summary()
        print(f"  {meth:9s} transplants={s['transplants']:4d} objective={s['objective']:9.3f} "
              f"2-cycles={s['cycles_2']:3d} 3-cycles={s['cycles_3']:3d} chains={s['chains']:3d} "
              f"time={s['runtime_s']:.3f}s status={s['status']}")
        if best is None or sol.objective > best.objective:
            best = sol
    if obj.p_success >= 1:
        ub = cycle_cover_bound(pool, obj, args.K)
        print(f"  polynomial upper bound (unbounded cycle cover): {ub.objective:.3f}")
    if args.json:
        with open(args.json, "w") as fh:
            json.dump({"pool": pool.describe(), "objective": obj.name, "method": best.method,
                       "summary": best.summary(), "cycles": best.cycles, "chains": best.chains}, fh, indent=2)
        print(f"plan written to {args.json}")
    if args.show:
        for c in best.cycles:
            names = " -> ".join(f"P{v}({_abo(pool.patient_abo[v])}/{_abo(pool.donor_abo[v])})" for v in c)
            print(f"    cycle: {names} -> back to P{c[0]}")
        for ch in best.chains:
            names = " -> ".join(f"P{v}" for v in ch[1:])
            print(f"    chain: altruist A{ch[0]} -> {names} -> waiting list")


def cmd_demo(_args):
    print("Kidney exchange demo: one Pakistani matching run (200 pairs, 10 altruists, related donors)\n")
    pool = generate_pool(200, 10, POPULATIONS["PK"], seed=2026)
    print(pool.describe())
    for label, L, K in (("2-way swaps only", 2, 0), ("2- and 3-way swaps", 3, 0), ("+ altruist chains (<=3)", 3, 3)):
        t = time.perf_counter()
        sol = solve_exact(pool, L, K)
        print(f"  {label:26s}: {sol.n_transplants:3d} transplants  ({time.perf_counter() - t:.2f}s, {sol.status})")
    g = greedy_online(pool, 3)
    print(f"  online greedy (L=3)       : {g.n_transplants:3d} transplants  ({g.runtime:.3f}s)")
    print(f"  upper bound (any cycles)  : {cycle_cover_bound(pool).objective:.0f}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="kidney-exchange", description="Provably optimal kidney-exchange clearing")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("solve", help="clear one pool")
    src = s.add_mutually_exclusive_group(required=True)
    src.add_argument("--preflib", help="path to a PrefLib .wmd file")
    src.add_argument("--generate", type=int, help="generate a pool with this many pairs")
    s.add_argument("--ndds", type=int, default=0, help="altruistic donors (generated pools)")
    s.add_argument("--pop", default="PK", choices=sorted(POPULATIONS), help="population model")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--L", type=int, default=3, help="maximum cycle length")
    s.add_argument("--K", type=int, default=0, help="maximum chain length (transplants)")
    s.add_argument("--method", default="exact", choices=METHODS + ("all",))
    s.add_argument("--beta", type=float, default=0.0, help="fairness bonus for cPRA >= 0.8 patients")
    s.add_argument("--p-success", type=float, default=1.0, help="arc success probability")
    s.add_argument("--time-limit", type=float, default=None,
                   help="soft limit in seconds (cycle enumeration cannot be interrupted)")
    s.add_argument("--json", help="write the chosen plan to this file")
    s.add_argument("--show", action="store_true", help="print every exchange")
    s.set_defaults(func=cmd_solve)
    d = sub.add_parser("demo", help="60-second demonstration")
    d.set_defaults(func=cmd_demo)
    args = ap.parse_args(argv)
    if args.cmd == "solve":
        _check_args(s, args)
    args.func(args)


if __name__ == "__main__":
    sys.exit(main())
