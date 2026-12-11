"""E10b - full cycle formulation in HiGHS vs price-and-fix on 512-pair PrefLib pools (900 s limit)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import CsvLog, preflib_instances  # noqa: E402
from kidney_exchange import enumerate_cycles, load_preflib  # noqa: E402
from kidney_exchange.solvers import solve_exact, solve_ilp  # noqa: E402

log = CsvLog("e10_cfdirect.csv")
done = log.done_keys(["instance"])
k = int(sys.argv[1]) if len(sys.argv) > 1 else 3
for n, path in [x for x in preflib_instances(512) if x[0] == 512][:k]:
    if (path.stem,) in done:
        continue
    pool = load_preflib(path)
    cyc = enumerate_cycles(pool.A, 3)
    a = solve_exact(pool, 3, cycles=cyc)
    b = solve_ilp(pool, 3, cycles=cyc, time_limit=900)
    log.write(dict(instance=path.stem, n=n, cycles=len(cyc), pf_time=a.runtime, pf_obj=a.objective,
                   cf_time=b.runtime, cf_obj=b.objective, cf_status=b.status))
    print("cf512", path.stem, round(a.runtime, 2), round(b.runtime, 1), b.status, flush=True)
