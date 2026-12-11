"""Core data model for a kidney-exchange pool.

Vertices
--------
* Pairs ``0 .. n-1``: an end-stage renal patient together with a willing but
  medically incompatible living donor.
* Non-directed donors (NDDs, "altruists") ``0 .. m-1``: donors with no paired
  patient. They can start a *chain*.

Arcs
----
``A[u, v] = True``  means the donor of pair *u* can give to the patient of pair *v*.
``B[a, v] = True``  means NDD *a* can give to the patient of pair *v*.

The compatibility digraph is stored as dense boolean matrices. For the pool
sizes of real programmes (10^2 - 10^3 pairs) this costs at most a few MB, gives
O(1) arc tests and lets numpy run row/column intersections as word-parallel
vector operations, which is what makes bounded cycle enumeration fast.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

ABO = ("O", "A", "B", "AB")
ABO_INDEX = {b: i for i, b in enumerate(ABO)}

#: ``ABO_COMPAT[d, r]`` - can a donor of blood group d give to a recipient of group r?
ABO_COMPAT = np.array(
    [
        # O     A      B      AB   <- recipient
        [True, True, True, True],  # donor O  (universal donor)
        [False, True, False, True],  # donor A
        [False, False, True, True],  # donor B
        [False, False, False, True],  # donor AB
    ],
    dtype=bool,
)

#: cPRA threshold above which a patient is called "highly sensitised"
HIGHLY_SENSITISED = 0.80


@dataclass
class Pool:
    """A kidney-exchange instance (one matching run)."""

    A: np.ndarray  # (n, n) bool, pair -> pair
    B: np.ndarray  # (m, n) bool, NDD  -> pair
    patient_abo: np.ndarray  # (n,) int8 in 0..3, or -1 if unknown
    donor_abo: np.ndarray  # (n,) int8
    ndd_abo: np.ndarray  # (m,) int8
    cpra: np.ndarray  # (n,) float in [0, 1]; probability of a positive crossmatch
    name: str = "pool"
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.A = np.ascontiguousarray(self.A, dtype=bool)
        n = self.A.shape[0]
        if self.B is None or self.B.size == 0:
            self.B = np.zeros((0, n), dtype=bool)
        self.B = np.ascontiguousarray(self.B, dtype=bool)
        assert self.A.shape == (n, n), "A must be square"
        assert self.B.shape[1] == n, "B must have one column per pair"
        np.fill_diagonal(self.A, False)  # a pair is incompatible with itself by definition

    # ------------------------------------------------------------------ sizes
    @property
    def n(self) -> int:
        return self.A.shape[0]

    @property
    def m(self) -> int:
        return self.B.shape[0]

    @property
    def n_arcs(self) -> int:
        return int(self.A.sum() + self.B.sum())

    @property
    def density(self) -> float:
        n = self.n
        return float(self.A.sum()) / max(1, n * (n - 1))

    @property
    def highly_sensitised(self) -> np.ndarray:
        return self.cpra >= HIGHLY_SENSITISED

    # -------------------------------------------------------------- helpers
    def subpool(self, pairs: np.ndarray, ndds: Optional[np.ndarray] = None, name: str | None = None) -> "Pool":
        """Induced sub-instance on the given pair (and NDD) indices."""
        pairs = np.asarray(pairs, dtype=np.int64)
        ndds = np.zeros(0, dtype=np.int64) if ndds is None else np.asarray(ndds, dtype=np.int64)
        return Pool(
            A=self.A[np.ix_(pairs, pairs)],
            B=self.B[np.ix_(ndds, pairs)] if ndds.size else np.zeros((0, pairs.size), bool),
            patient_abo=self.patient_abo[pairs],
            donor_abo=self.donor_abo[pairs],
            ndd_abo=self.ndd_abo[ndds] if ndds.size else np.zeros(0, np.int8),
            cpra=self.cpra[pairs],
            name=name or f"{self.name}[sub]",
            meta=dict(self.meta, parent=self.name),
        )

    def describe(self) -> dict:
        outdeg = self.A.sum(1)
        indeg = self.A.sum(0)
        return {
            "name": self.name,
            "pairs": self.n,
            "ndds": self.m,
            "arcs": self.n_arcs,
            "density": round(self.density, 4),
            "mean_out_degree": round(float(outdeg.mean()) if self.n else 0.0, 2),
            "isolated_pairs": int(((outdeg == 0) | (indeg == 0)).sum()),
            "highly_sensitised": int(self.highly_sensitised.sum()),
        }


@dataclass
class Solution:
    """Vertex-disjoint set of exchanges chosen by a solver."""

    cycles: list  # list[tuple[int, ...]]; cycle (v0, v1, .., vk-1): donor v_i -> patient v_{i+1}
    chains: list = field(default_factory=list)  # list[tuple[ndd, v1, .., vk]]: NDD -> v1 -> ... -> vk
    objective: float = 0.0
    method: str = ""
    runtime: float = 0.0
    status: str = "ok"
    bound: Optional[float] = None  # best proven upper bound on the objective (if any)
    meta: dict = field(default_factory=dict)

    @property
    def n_transplants(self) -> int:
        return sum(len(c) for c in self.cycles) + sum(len(ch) - 1 for ch in self.chains)

    @property
    def gap(self) -> Optional[float]:
        if self.bound is None or self.bound <= 0:
            return None
        return max(0.0, (self.bound - self.objective) / self.bound)

    def matched_pairs(self) -> set:
        s = set()
        for c in self.cycles:
            s.update(c)
        for ch in self.chains:
            s.update(ch[1:])
        return s

    def summary(self) -> dict:
        lens = [len(c) for c in self.cycles]
        return {
            "method": self.method,
            "status": self.status,
            "transplants": self.n_transplants,
            "objective": round(self.objective, 4),
            "bound": None if self.bound is None else round(self.bound, 4),
            "gap": None if self.gap is None else round(self.gap, 5),
            "cycles_2": lens.count(2),
            "cycles_3": lens.count(3),
            "cycles_4plus": sum(1 for x in lens if x >= 4),
            "chains": len(self.chains),
            "runtime_s": round(self.runtime, 4),
        }


class InvalidSolution(AssertionError):
    pass


def validate(pool: Pool, sol: Solution, max_cycle: int, max_chain: int = 0) -> None:
    """Independent feasibility checker. Raises ``InvalidSolution`` on any violation.

    Checks: every arc exists, cycles respect the length cap, chains start at an
    NDD and respect their cap, and no pair or NDD is used twice.
    """
    used_pairs: set = set()
    used_ndds: set = set()
    for c in sol.cycles:
        if not (2 <= len(c) <= max_cycle):
            raise InvalidSolution(f"cycle {c} violates length cap {max_cycle}")
        for i, u in enumerate(c):
            v = c[(i + 1) % len(c)]
            if not pool.A[u, v]:
                raise InvalidSolution(f"cycle {c}: arc {u}->{v} does not exist")
            if u in used_pairs:
                raise InvalidSolution(f"pair {u} used twice")
            used_pairs.add(u)
    for ch in sol.chains:
        a, rest = ch[0], ch[1:]
        if not (1 <= len(rest) <= max_chain):
            raise InvalidSolution(f"chain {ch} violates length cap {max_chain}")
        if a in used_ndds:
            raise InvalidSolution(f"NDD {a} used twice")
        used_ndds.add(a)
        if not pool.B[a, rest[0]]:
            raise InvalidSolution(f"chain {ch}: NDD arc {a}->{rest[0]} does not exist")
        for u, v in zip(rest, rest[1:]):
            if not pool.A[u, v]:
                raise InvalidSolution(f"chain {ch}: arc {u}->{v} does not exist")
        for v in rest:
            if v in used_pairs:
                raise InvalidSolution(f"pair {v} used twice")
            used_pairs.add(v)
