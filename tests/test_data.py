"""Data-layer tests: PrefLib parser, generator calibration, population genetics."""
from pathlib import Path

import numpy as np
import pytest

from kidney_exchange import PK, US, generate_pool, load_preflib
from kidney_exchange.generator import _PK_PHENO, _sample_related, bernstein_alleles, hw_phenotypes
from kidney_exchange.model import ABO_COMPAT

DATA = Path(__file__).resolve().parents[1] / "data" / "preflib_small"


def preflib_files(pairs):
    out = []
    for p in sorted(DATA.glob("*.wmd")):
        with open(p) as fh:
            for line in fh:
                if line.startswith("# TITLE:"):
                    if f"- {pairs} with 0" in line:
                        out.append(p)
                    break
    return out


@pytest.mark.skipif(not DATA.exists(), reason="bundled PrefLib sample missing")
def test_preflib_parser_consistent_with_metadata():
    files = preflib_files(64)
    assert files, "no 64-pair instances found"
    for f in files:
        pool = load_preflib(f, use_cache=False)
        assert pool.n == 64 and pool.m == 0
        # arcs must respect ABO compatibility
        d, r = np.nonzero(pool.A)
        assert ABO_COMPAT[pool.donor_abo[d], pool.patient_abo[r]].all()
        # Out-Deg column of the .dat file equals the parsed out-degree
        import pandas as pd

        dat = pd.read_csv(f.with_suffix(".dat"))
        assert (dat["Out-Deg"].to_numpy() == pool.A.sum(1)).all()


def test_generator_only_incompatible_pairs():
    pool = generate_pool(400, 5, "US", seed=1)
    own_abo_ok = ABO_COMPAT[pool.donor_abo, pool.patient_abo]
    # every pair that is ABO-compatible with its own donor must be sensitised enough to have failed crossmatch
    assert (pool.cpra[own_abo_ok] > 0).all()
    assert pool.n == 400 and pool.m == 5


def test_generator_reproduces_preflib_density():
    """Saidman generator should match PrefLib's density (about 0.25 for 128 pairs)."""
    files = preflib_files(128)
    if not files:
        pytest.skip("PrefLib sample missing")
    ref = np.mean([load_preflib(f).density for f in files])
    ours = np.mean([generate_pool(128, 0, "US", seed=s).density for s in range(30)])
    assert abs(ours - ref) / ref < 0.08


def test_bernstein_roundtrip():
    a = bernstein_alleles(_PK_PHENO)
    ph = hw_phenotypes(a)
    obs = np.array([_PK_PHENO[k] for k in ("O", "A", "B", "AB")])
    obs = obs / obs.sum()
    assert np.abs(ph - obs).max() < 0.02


def test_sibling_abo_correlation():
    """Siblings share blood groups far more often than strangers (Mendelian inheritance)."""
    rng = np.random.default_rng(0)
    p, d = _sample_related(rng, PK.alleles, 200_000, "sibling")
    same_sib = (p == d).mean()
    pheno = hw_phenotypes(PK.alleles)
    same_random = float((pheno ** 2).sum())
    assert same_sib > same_random + 0.1
    # each sibling's marginal is still the population distribution
    marg = np.bincount(p, minlength=4) / p.size
    assert np.abs(marg - pheno).max() < 0.01
