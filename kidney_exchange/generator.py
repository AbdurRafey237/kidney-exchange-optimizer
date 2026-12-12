"""Realistic pool generator.

Two population models are provided.

``US`` (Saidman et al., Transplantation 2006)
    The generator behind the PrefLib benchmark. Patient and donor blood groups
    are drawn independently from US frequencies; sensitisation (PRA) comes in three
    bands; a wife whose husband is her donor is more sensitised (pregnancy).
    Constants are copied from Dickerson's reference implementation and the code
    reproduces PrefLib's arc density (see tests / experiments).

``PK`` (this project)
    Same clinical model, but calibrated to Pakistan:

    * ABO phenotype frequencies of Pakistani blood donors (Islamabad/Rawalpindi,
      B > O > A > AB), converted to allele frequencies with Bernstein's method.
    * Pakistani law (Transplantation of Human Organs and Tissues Act 2010) only
      allows close relatives and spouses to donate. Related donors share genes, so
      patient and donor blood groups are *correlated*. We therefore sample genotypes
      under Hardy-Weinberg equilibrium and pass alleles down Mendelian lines for
      sibling and parent/offspring pairs; spouses are genetically unrelated.
      Relationship mix follows a PKLI (Lahore) donor study.

Only pairs that are incompatible with their own donor (ABO mismatch or positive
crossmatch) enter the pool - compatible pairs transplant directly.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .model import ABO_COMPAT, Pool


def bernstein_alleles(pheno: dict) -> np.ndarray:
    """Allele frequencies (p_O, p_A, p_B) from phenotype frequencies (Bernstein 1925)."""
    tot = sum(pheno.values())
    O, A, B = pheno["O"] / tot, pheno["A"] / tot, pheno["B"] / tot
    r = np.sqrt(O)
    p = 1 - np.sqrt(B + O)
    q = 1 - np.sqrt(A + O)
    v = np.array([r, p, q])
    return v / v.sum()


def hw_phenotypes(alleles: np.ndarray) -> np.ndarray:
    """Hardy-Weinberg phenotype frequencies (O, A, B, AB) from allele frequencies (O, A, B)."""
    r, p, q = alleles
    return np.array([r * r, p * p + 2 * p * r, q * q + 2 * q * r, 2 * p * q])


@dataclass
class Population:
    name: str
    patient_abo: np.ndarray  # phenotype frequencies O, A, B, AB (used for unrelated draws)
    donor_abo: np.ndarray
    alleles: np.ndarray | None = None  # (O, A, B) allele frequencies for related donors
    # relationship mix: unrelated (incl. spouse), sibling, parent/offspring
    relation_mix: dict = field(default_factory=lambda: {"unrelated": 1.0})
    p_spouse_given_unrelated: float = 0.4897
    p_female: float = 0.4090
    pra_bands: tuple = ((0.7019, 0.05), (0.2, 0.45), (0.0981, 0.90))  # (probability, crossmatch-positive prob)
    spousal_pra_compat: float = 0.75


#: Saidman et al. (2006) constants as used in the PrefLib generator
US = Population(
    name="US (Saidman/PrefLib)",
    patient_abo=np.array([0.4814, 0.3373, 0.1428, 0.0385]),
    donor_abo=np.array([0.4814, 0.3373, 0.1428, 0.0385]),
)

#: Pakistani blood donors, Islamabad-Rawalpindi (J. Med. Allied Sci. 2023):
#: B 34.8 %, O 31.0 %, A 24.2 %, AB 9.9 % (Rh+ and Rh- summed)
_PK_PHENO = {"O": 31.0, "A": 24.2, "B": 34.8, "AB": 9.9}
_PK_ALLELES = bernstein_alleles(_PK_PHENO)
_pk = np.array([_PK_PHENO[k] for k in ("O", "A", "B", "AB")])
_pk = _pk / _pk.sum()

#: Pakistan with independent (unrelated) donors - isolates the blood-group effect
PK_UNRELATED = Population(name="PK (unrelated donors)", patient_abo=_pk, donor_abo=_pk, alleles=_PK_ALLELES)

#: Pakistan with legally-required related donors.
#: PKLI Lahore donor study (JPMA 2024): brother-sister 34.1 %, wife-husband 24.4 %;
#: remainder assigned to parent/offspring and other relatives (assumption, see report).
PK = Population(
    name="PK (related donors)",
    patient_abo=_pk,
    donor_abo=_pk,
    alleles=_PK_ALLELES,
    relation_mix={"unrelated": 0.30, "sibling": 0.35, "parent": 0.35},
    p_spouse_given_unrelated=0.244 / 0.30,
)

POPULATIONS = {"US": US, "PK": PK, "PK_UNRELATED": PK_UNRELATED}


# ---------------------------------------------------------------- genetics
def _phenotype(a1: np.ndarray, a2: np.ndarray) -> np.ndarray:
    """Genotype (two alleles coded 0=O,1=A,2=B) -> phenotype code 0=O,1=A,2=B,3=AB."""
    has_a = (a1 == 1) | (a2 == 1)
    has_b = (a1 == 2) | (a2 == 2)
    out = np.zeros(a1.shape, dtype=np.int8)
    out[has_a & ~has_b] = 1
    out[has_b & ~has_a] = 2
    out[has_a & has_b] = 3
    return out


def _sample_related(rng: np.random.Generator, alleles: np.ndarray, k: int, kind: str):
    """Sample k (patient, donor) phenotype pairs for related donors."""
    draw = lambda: rng.choice(3, size=k, p=alleles)  # noqa: E731
    pick = lambda x, y: np.where(rng.random(k) < 0.5, x, y)  # noqa: E731
    if kind == "sibling":
        f1, f2, m1, m2 = draw(), draw(), draw(), draw()
        c1 = (pick(f1, f2), pick(m1, m2))
        c2 = (pick(f1, f2), pick(m1, m2))
        return _phenotype(*c1), _phenotype(*c2)
    if kind == "parent":
        p1, p2, q1 = draw(), draw(), draw()  # parent genotype (p1,p2), other parent contributes q1
        child = (pick(p1, p2), q1)
        par = _phenotype(p1, p2)
        ch = _phenotype(*child)
        flip = rng.random(k) < 0.5  # parent donates to child, or child to parent
        return np.where(flip, ch, par).astype(np.int8), np.where(flip, par, ch).astype(np.int8)
    raise ValueError(kind)


# ---------------------------------------------------------------- generator
def _draw_pairs(rng: np.random.Generator, pop: Population, k: int):
    kinds = list(pop.relation_mix.keys())
    probs = np.array([pop.relation_mix[x] for x in kinds], dtype=float)
    probs /= probs.sum()
    rel = rng.choice(len(kinds), size=k, p=probs)
    pat = np.empty(k, np.int8)
    don = np.empty(k, np.int8)
    spouse = np.zeros(k, bool)
    for idx, kind in enumerate(kinds):
        sel = rel == idx
        cnt = int(sel.sum())
        if cnt == 0:
            continue
        if kind == "unrelated" or pop.alleles is None:
            pat[sel] = rng.choice(4, size=cnt, p=pop.patient_abo)
            don[sel] = rng.choice(4, size=cnt, p=pop.donor_abo)
            spouse[sel] = rng.random(cnt) < pop.p_spouse_given_unrelated
        else:
            p, d = _sample_related(rng, pop.alleles, cnt, kind)
            pat[sel], don[sel] = p, d
    female = rng.random(k) < pop.p_female
    wife = female & spouse
    # PRA band -> probability of positive crossmatch against a random donor
    band_p = np.array([b[0] for b in pop.pra_bands])
    band_x = np.array([b[1] for b in pop.pra_bands])
    band = rng.choice(len(band_p), size=k, p=band_p / band_p.sum())
    cpra = band_x[band].copy()
    cpra[wife] = 1.0 - pop.spousal_pra_compat * (1.0 - cpra[wife])
    own_compatible = ABO_COMPAT[don, pat] & (rng.random(k) >= cpra)
    return pat, don, cpra, wife, own_compatible


def generate_pool(n_pairs: int, n_ndds: int = 0, pop: Population | str = "US", seed: int | None = None,
                  name: str | None = None) -> Pool:
    """Generate a pool of ``n_pairs`` *incompatible* pairs and ``n_ndds`` altruists.

    Arcs are sampled exactly as in Saidman et al.: ABO compatibility and an
    independent crossmatch that is positive with probability cPRA(patient).
    """
    if n_pairs < 1:
        raise ValueError(f"n_pairs must be at least 1, got {n_pairs}")
    if n_ndds < 0:
        raise ValueError(f"n_ndds cannot be negative, got {n_ndds}")
    if isinstance(pop, str):
        pop = POPULATIONS[pop]
    rng = np.random.default_rng(seed)
    pats, dons, cpras, wives = [], [], [], []
    have, drawn, n_comp = 0, 0, 0
    while have < n_pairs:
        k = max(64, 2 * (n_pairs - have))
        pat, don, cpra, wife, own = _draw_pairs(rng, pop, k)
        keep = ~own
        drawn += k
        n_comp += int(own.sum())
        pats.append(pat[keep]); dons.append(don[keep]); cpras.append(cpra[keep]); wives.append(wife[keep])
        have += int(keep.sum())
    pat = np.concatenate(pats)[:n_pairs]
    don = np.concatenate(dons)[:n_pairs]
    cpra = np.concatenate(cpras)[:n_pairs]
    wife = np.concatenate(wives)[:n_pairs]

    A = ABO_COMPAT[np.ix_(don, pat)] & (rng.random((n_pairs, n_pairs)) >= cpra[None, :])
    np.fill_diagonal(A, False)
    ndd_abo = rng.choice(4, size=n_ndds, p=pop.donor_abo).astype(np.int8)
    B = ABO_COMPAT[np.ix_(ndd_abo, pat)] & (rng.random((n_ndds, n_pairs)) >= cpra[None, :])
    return Pool(
        A=A, B=B, patient_abo=pat, donor_abo=don, ndd_abo=ndd_abo, cpra=cpra,
        name=name or f"{pop.name.split()[0]}-{n_pairs}p{n_ndds}a-s{seed}",
        meta={"population": pop.name, "seed": seed, "wife": wife,
              "share_compatible_pairs": n_comp / max(1, drawn)},
    )


def generate_universe(n_pairs: int, pop: Population | str = "US", seed: int | None = None) -> Pool:
    """A large pool used as an arrival stream in the dynamic simulation."""
    return generate_pool(n_pairs, 0, pop, seed, name=f"universe-{n_pairs}")
