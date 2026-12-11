"""Correctness tests: every solver is checked against independent brute force."""
import itertools

import numpy as np
import pytest
from scipy.sparse.csgraph import connected_components

from kidney_exchange import (ABO_COMPAT, Objective, enumerate_chains, enumerate_cycles, generate_pool, greedy,
                     solve_ilp, solve_matching, validate)
from kidney_exchange.graph import bfs_dist_from_sources, prune_to_cycles, tarjan_scc
from kidney_exchange.model import InvalidSolution, Pool, Solution
from kidney_exchange.solvers import cycle_cover_bound, solve_exact
from kidney_exchange.solvers.ilp import solve_ilp_enumerated_chains
from kidney_exchange.solvers.oracle import brute_force_chains, brute_force_cycles, oracle_optimum


def random_pool(n, m, density, seed):
    rng = np.random.default_rng(seed)
    A = rng.random((n, n)) < density
    np.fill_diagonal(A, False)
    B = rng.random((m, n)) < density
    cpra = rng.choice([0.05, 0.45, 0.9], size=n)
    z = np.zeros(n, np.int8)
    return Pool(A=A, B=B, patient_abo=z, donor_abo=z, ndd_abo=np.zeros(m, np.int8), cpra=cpra, name=f"rnd{seed}")


# ----------------------------------------------------------------- blood groups
def test_abo_table():
    O, A_, B_, AB = range(4)
    assert ABO_COMPAT[O].all()  # O is the universal donor
    assert ABO_COMPAT[:, AB].all()  # AB is the universal recipient
    assert not ABO_COMPAT[A_, B_] and not ABO_COMPAT[B_, A_]
    assert ABO_COMPAT.sum() == 9


# ------------------------------------------------------------------ graph parts
@pytest.mark.parametrize("seed", range(25))
def test_tarjan_matches_scipy(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 60))
    A = rng.random((n, n)) < rng.uniform(0.01, 0.2)
    ours = tarjan_scc(A)
    _, ref = connected_components(A, directed=True, connection="strong")
    # same partition (labels may differ)
    for i in range(n):
        for j in range(n):
            assert (ours[i] == ours[j]) == (ref[i] == ref[j])


def test_scc_pruning_keeps_all_cycles():
    for seed in range(10):
        p = random_pool(12, 0, 0.15, seed)
        assert set(brute_force_cycles(p.A, 4)) == set(brute_force_cycles(prune_to_cycles(p.A), 4))


def test_bfs_distances():
    A = np.zeros((5, 5), bool)
    A[0, 1] = A[1, 2] = A[2, 3] = True
    d = bfs_dist_from_sources(A, np.array([1, 0, 0, 0, 0], bool), 10)
    assert d.tolist()[:4] == [0, 1, 2, 3] and np.isinf(d[4])


# ------------------------------------------------------------------ enumeration
@pytest.mark.parametrize("L", [2, 3, 4, 5])
@pytest.mark.parametrize("seed", range(12))
def test_cycle_enumeration_exact(L, seed):
    n = 9 if L == 5 else 11
    p = random_pool(n, 0, [0.15, 0.3, 0.5][seed % 3], seed)
    got = enumerate_cycles(p.A, L).as_tuples()
    assert len(got) == len(set(got)), "a cycle was reported twice"
    assert set(got) == set(brute_force_cycles(p.A, L))


@pytest.mark.parametrize("seed", range(10))
def test_chain_enumeration_exact(seed):
    p = random_pool(9, 2, 0.3, seed)
    assert set(enumerate_chains(p.A, p.B, 3)) == set(brute_force_chains(p.A, p.B, 3))


# ------------------------------------------------------------------ optimality
CASES = [(L, K, seed) for L in (2, 3, 4) for K in (0, 2, 3) for seed in range(6)]


@pytest.mark.parametrize("L,K,seed", CASES)
def test_ilp_equals_oracle(L, K, seed):
    m = 0 if K == 0 else 2
    p = random_pool(13, m, [0.12, 0.25, 0.4][seed % 3], 1000 + seed)
    sol = solve_ilp(p, L, K)
    validate(p, sol, L, K)
    assert sol.objective == pytest.approx(oracle_optimum(p, L, K))


@pytest.mark.parametrize("L,K,seed", CASES)
def test_price_and_fix_equals_oracle(L, K, seed):
    m = 0 if K == 0 else 2
    p = random_pool(13, m, [0.12, 0.25, 0.4][seed % 3], 1000 + seed)
    sol = solve_exact(p, L, K)
    validate(p, sol, L, K)
    assert sol.status == "optimal"
    assert sol.objective == pytest.approx(oracle_optimum(p, L, K))


@pytest.mark.parametrize("seed", range(12))
def test_price_and_fix_equals_full_ilp_realistic(seed):
    """Larger realistic pools (cycles + chains, several objectives): price-and-fix == full model."""
    p = generate_pool(70, 4 if seed % 2 else 0, "PK" if seed % 3 else "US", seed=seed)
    K = 3 if p.m else 0
    for obj in (Objective(), Objective(beta=2.0), Objective(p_success=0.75)):
        a = solve_exact(p, 3, K, obj)
        b = solve_ilp(p, 3, K, obj)
        validate(p, a, 3, K)
        assert a.status == "optimal"
        assert a.objective == pytest.approx(b.objective, rel=1e-7, abs=1e-7)


@pytest.mark.parametrize("seed", range(8))
def test_ilp_fair_and_failure_objectives(seed):
    p = random_pool(12, 2, 0.3, 2000 + seed)
    for obj in (Objective(beta=3.0), Objective(p_success=0.7), Objective(beta=1.0, p_success=0.8)):
        ref = oracle_optimum(p, 3, 3, obj)
        for solver in (solve_ilp, solve_exact):
            sol = solver(p, 3, 3, obj)
            validate(p, sol, 3, 3)
            assert sol.objective == pytest.approx(ref, rel=1e-6)


@pytest.mark.parametrize("seed", range(6))
def test_picef_equals_enumerated_chains(seed):
    p = generate_pool(25, 3, "US", seed=seed)
    a = solve_ilp(p, 3, 3)
    b = solve_ilp_enumerated_chains(p, 3, 3)
    assert a.objective == pytest.approx(b.objective)


@pytest.mark.parametrize("seed", range(10))
def test_matching_equals_ilp_with_L2(seed):
    p = generate_pool(40, 0, "US", seed=seed)
    assert solve_matching(p).objective == pytest.approx(solve_ilp(p, 2).objective)


@pytest.mark.parametrize("seed", range(10))
def test_bound_sandwich(seed):
    """OPT(L=2) <= OPT(L=3) <= OPT(L=4) <= cycle cover, for count and fairness objectives."""
    p = generate_pool(35, 0, "US", seed=50 + seed)
    for obj in (Objective(), Objective(beta=2.0)):
        o2, o3, o4 = (solve_ilp(p, L, 0, obj).objective for L in (2, 3, 4))
        ub = cycle_cover_bound(p, obj).objective
        assert o2 <= o3 + 1e-9 <= o4 + 2e-9 <= ub + 3e-9


def test_lp_relaxation_is_upper_bound():
    for seed in range(5):
        p = generate_pool(60, 3, "US", seed=seed)
        lp = solve_ilp(p, 3, 3, lp_relaxation=True).objective
        ip = solve_ilp(p, 3, 3).objective
        assert lp >= ip - 1e-7


# ------------------------------------------------------------------ heuristics
@pytest.mark.parametrize("seed", range(10))
def test_greedy_feasible_and_approximation(seed):
    p = generate_pool(60, 4, "US", seed=seed)
    opt = solve_ilp(p, 3, 0).objective
    for ls in (False, True):
        g = greedy(p, 3, 0, local_search=ls)
        validate(p, g, 3, 0)
        assert g.objective >= opt / 3 - 1e-9  # proven L-approximation
        assert g.objective <= opt + 1e-9
    g = greedy(p, 3, 3, local_search=True)
    validate(p, g, 3, 3)


def test_local_search_never_worse():
    for seed in range(8):
        p = generate_pool(80, 0, "US", seed=300 + seed)
        assert greedy(p, 3, local_search=True).objective >= greedy(p, 3).objective


# ------------------------------------------------------------------ validator
def test_validator_rejects_bad_solutions():
    p = random_pool(6, 1, 0.0, 0)
    p.A[0, 1] = p.A[1, 0] = p.A[1, 2] = p.A[2, 0] = True
    p.B[0, 3] = True
    validate(p, Solution([(0, 1)], [(0, 3)]), 2, 1)
    with pytest.raises(InvalidSolution):
        validate(p, Solution([(0, 1), (1, 2, 0)], []), 3)  # vertex reused
    with pytest.raises(InvalidSolution):
        validate(p, Solution([(0, 2)], []), 2)  # missing arc
    with pytest.raises(InvalidSolution):
        validate(p, Solution([(0, 1, 2)], []), 2)  # too long
    with pytest.raises(InvalidSolution):
        validate(p, Solution([], [(0, 4)]), 3, 3)  # NDD arc missing


# ------------------------------------------------------------------ classroom example (report Fig. 1, slides 4-7)
def test_classroom_example_2_3_6():
    """Six families + one altruist: 2-way only -> 2, with 3-cycles -> 3, with the O altruist chain -> 6."""
    from kidney_exchange.model import ABO_INDEX as T
    fams = [("O", "A", False), ("A", "B", False), ("B", "A", False), ("A", "AB", False), ("A", "A", True), ("O", "O", True)]
    pat = np.array([T[p] for p, _, _ in fams], np.int8)
    don = np.array([T[d] for _, d, _ in fams], np.int8)
    A = ABO_COMPAT[np.ix_(don, pat)].copy()
    np.fill_diagonal(A, False)  # crossmatch-positive pairs (5, 6) only reject their own donor
    z = np.zeros(6)
    no_alt = Pool(A=A, B=np.zeros((0, 6), bool), patient_abo=pat, donor_abo=don, ndd_abo=np.zeros(0, np.int8), cpra=z)
    alt = Pool(A=A, B=ABO_COMPAT[np.ix_([T["O"]], pat)], patient_abo=pat, donor_abo=don,
               ndd_abo=np.array([T["O"]], np.int8), cpra=z)
    assert solve_ilp(no_alt, 2).n_transplants == 2
    s3 = solve_ilp(no_alt, 3)
    assert s3.n_transplants == 3 and s3.cycles[0] == (1, 2, 4)  # Bilal -> Farah -> Ayesha
    s6 = solve_ilp(alt, 3, 3)
    validate(alt, s6, 3, 3)
    assert s6.n_transplants == 6
    assert oracle_optimum(alt, 3, 3) == 6
