"""Regression tests for the minor fixes (time limit, input checks)."""
import pytest

from kidney_exchange import Objective, generate_pool, solve_exact, solve_ilp, validate
from kidney_exchange.__main__ import main


@pytest.mark.parametrize("K,ndds", [(0, 0), (3, 8)])
def test_tiny_time_limit_still_returns_a_feasible_plan(K, ndds):
    pool = generate_pool(250, ndds, "PK", seed=3)
    sol = solve_exact(pool, 3, K, time_limit=0.001)
    validate(pool, sol, 3, K)
    assert sol.status in ("optimal", "time_limit")
    assert sol.n_transplants > 0  # used to come back empty with status "failed"
    if not sol.meta["cg_complete"]:
        assert sol.bound is None  # a cut-short LP is not an upper bound
    if sol.bound is not None:
        assert sol.bound >= sol.objective - 1e-6


def test_greedy_fallback_when_mip_gets_no_time(monkeypatch):
    import kidney_exchange.solvers.pricefix as pf
    from kidney_exchange.model import Solution
    monkeypatch.setattr(pf, "solve_ilp", lambda *a, **k: Solution([], [], 0.0, "ilp", 0.0, "failed"))
    pool = generate_pool(120, 5, "PK", seed=2)
    sol = pf.solve_exact(pool, 3, 3, time_limit=0.001)
    validate(pool, sol, 3, 3)
    assert sol.meta["greedy_fallback"] and sol.n_transplants > 0 and sol.status == "time_limit"


def test_no_time_limit_still_optimal_and_matches_full_model():
    pool = generate_pool(60, 4, "PK", seed=5)
    obj = Objective(beta=0.5)
    a = solve_exact(pool, 3, 3, obj)
    b = solve_ilp(pool, 3, 3, obj)
    assert a.status == "optimal" and a.meta["cg_complete"] and not a.meta["greedy_fallback"]
    assert a.objective == pytest.approx(b.objective)


@pytest.mark.parametrize("n,m", [(0, 0), (-3, 0), (10, -1)])
def test_generate_pool_rejects_bad_sizes(n, m):
    with pytest.raises(ValueError):
        generate_pool(n, m, "PK", seed=0)


@pytest.mark.parametrize("bad", [
    ["--generate", "0"], ["--generate", "20", "--L", "1"], ["--generate", "20", "--K", "-1"],
    ["--generate", "20", "--ndds", "-2"], ["--generate", "20", "--p-success", "0"],
    ["--generate", "20", "--p-success", "1.5"], ["--generate", "20", "--beta", "-1"],
    ["--generate", "20", "--time-limit", "0"], ["--generate", "20", "--time-limit", "nan"],
    ["--generate", "20", "--beta", "nan"],
])
def test_cli_rejects_bad_arguments(bad):
    with pytest.raises(SystemExit) as e:
        main(["solve", *bad])
    assert e.value.code == 2


def test_cli_show_and_json(tmp_path, capsys):
    out = tmp_path / "plan.json"
    main(["solve", "--generate", "40", "--ndds", "3", "--K", "3", "--show", "--json", str(out)])
    assert out.exists() and "transplants" in out.read_text()
    assert "cycle:" in capsys.readouterr().out
