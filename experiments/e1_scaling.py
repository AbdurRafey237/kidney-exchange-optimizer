"""E1 - Scaling and solution quality on the PrefLib benchmark (all 0-altruist instances).

For every instance (16 ... 2048 pairs) run every algorithm and log transplants,
runtime, cycle counts and bounds. Resumable: finished (instance, method) rows are skipped.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import CsvLog, preflib_instances  # noqa: E402

from kidney_exchange import enumerate_cycles, load_preflib, validate  # noqa: E402
from kidney_exchange.solvers import cycle_cover_bound, greedy, greedy_online, solve_exact, solve_matching  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-pairs", type=int, default=2048)
    ap.add_argument("--fresh", action="store_true")
    args = ap.parse_args()
    log = CsvLog("e1_scaling.csv", fresh=args.fresh)
    done = log.done_keys(["instance", "method"])
    for n, path in preflib_instances(args.max_pairs):
        pool = load_preflib(path)
        inst = path.stem
        base = {"instance": inst, "pairs": n, "arcs": int(pool.A.sum()), "density": round(pool.density, 5)}
        t = time.perf_counter()
        cyc = enumerate_cycles(pool.A, 3)
        t_enum = time.perf_counter() - t
        counts = cyc.counts()
        base.update({"cycles2": counts.get(2, 0), "cycles3": counts.get(3, 0), "t_enum": round(t_enum, 5)})
        runs = [
            ("online-greedy", lambda: greedy_online(pool, 3), False),
            ("greedy", lambda: greedy(pool, 3, cycles=cyc), True),
            ("greedy+LS", lambda: greedy(pool, 3, cycles=cyc, local_search=True), True),
            ("matching L=2", lambda: solve_matching(pool), False),
            ("cycle-cover UB", lambda: cycle_cover_bound(pool), False),
            ("price-and-fix", lambda: solve_exact(pool, 3, cycles=cyc), True),
        ]
        for name, fn, uses_enum in runs:
            if (inst, name) in done:
                continue
            sol = fn()
            if name != "cycle-cover UB":
                validate(pool, sol, 3 if name != "matching L=2" else 2)
            rt = sol.runtime + (t_enum if uses_enum else 0.0)
            row = dict(base, method=name, transplants=sol.n_transplants if name != "cycle-cover UB" else sol.objective,
                       runtime=round(rt, 5), status=sol.status,
                       cycles_2=sum(1 for c in sol.cycles if len(c) == 2),
                       cycles_3=sum(1 for c in sol.cycles if len(c) == 3),
                       meta={k: v for k, v in sol.meta.items() if isinstance(v, (int, float, str, bool))})
            log.write(row)
            print(f"{inst} n={n} {name:15s} tx={row['transplants']} t={rt:.3f}s", flush=True)
        del cyc


if __name__ == "__main__":
    main()
