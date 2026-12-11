"""E8 - Peak memory (resident set size) of each algorithm, each run in a fresh process."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import CsvLog, preflib_instances  # noqa: E402

CHILD = r"""
import sys, resource, time, json
sys.path.insert(0, {root!r})
from kidney_exchange import load_preflib, enumerate_cycles
from kidney_exchange.solvers import greedy, greedy_online, solve_exact, solve_matching, cycle_cover_bound
pool = load_preflib({path!r})
base = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
t = time.perf_counter()
m = {method!r}
if m == "baseline": tx = 0
elif m == "online-greedy": tx = greedy_online(pool, 3).n_transplants
elif m == "matching L=2": tx = solve_matching(pool).n_transplants
elif m == "cycle-cover UB": tx = cycle_cover_bound(pool).objective
else:
    cyc = enumerate_cycles(pool.A, 3)
    if m == "greedy": tx = greedy(pool, 3, cycles=cyc).n_transplants
    elif m == "greedy+LS": tx = greedy(pool, 3, cycles=cyc, local_search=True).n_transplants
    elif m == "price-and-fix": tx = solve_exact(pool, 3, cycles=cyc).n_transplants
print(json.dumps({{"peak_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, "base_mb": base / 1024,
                  "tx": tx, "secs": time.perf_counter() - t}}))
"""


def main():
    log = CsvLog("e8_memory.csv", fresh=True)
    root = str(Path(__file__).resolve().parents[1])
    seen = set()
    for n, path in preflib_instances(2048):
        if n not in (256, 512, 1024, 2048) or n in seen:
            continue
        seen.add(n)
        for method in ("baseline", "online-greedy", "matching L=2", "cycle-cover UB", "greedy", "greedy+LS", "price-and-fix"):
            out = subprocess.run([sys.executable, "-c", CHILD.format(root=root, path=str(path), method=method)],
                                 capture_output=True, text=True)
            r = json.loads(out.stdout.strip().splitlines()[-1])
            log.write(dict(n=n, instance=path.stem, method=method, **r))
            print(n, method, r, flush=True)


if __name__ == "__main__":
    main()
