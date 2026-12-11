"""Objective functions (what a "good" exchange means to each stakeholder).

* ``count``     - patients as a whole: maximise the number of transplants.
* ``fair(beta)`` - highly sensitised patients: each transplant to a patient with
  cPRA >= 0.8 is worth ``1 + beta``. beta = 0 is utilitarian; large beta is
  (approximately) lexicographic priority for the hardest-to-match patients.
* ``failure(p)`` - transplant centres/donors: every planned arc survives the
  final crossmatch with probability p. A cycle is all-or-nothing, so its expected
  value is |c| * p^|c|; in a chain the k-th recipient is reached with probability
  p^k. Long cycles are therefore penalised automatically.

The weights are additive over recipients, which is what lets one integer program
serve every stakeholder by changing only its objective vector.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .enumerate import CycleSet
from .model import Pool


@dataclass(frozen=True)
class Objective:
    beta: float = 0.0  # fairness bonus per highly-sensitised recipient
    p_success: float = 1.0  # arc success probability (1.0 = deterministic)

    @property
    def name(self) -> str:
        parts = []
        if self.beta:
            parts.append(f"fair(beta={self.beta:g})")
        if self.p_success < 1:
            parts.append(f"failure-aware(p={self.p_success:g})")
        return "+".join(parts) or "max-transplants"

    def vertex_weights(self, pool: Pool) -> np.ndarray:
        return 1.0 + self.beta * pool.highly_sensitised.astype(float)

    def cycle_weights(self, pool: Pool, cyc: CycleSet) -> np.ndarray:
        if len(cyc) == 0:
            return np.zeros(0)
        vw = np.append(self.vertex_weights(pool), 0.0)  # index -1 (padding) -> weight 0
        w = vw[cyc.verts].sum(axis=1)
        if self.p_success < 1:
            w = w * self.p_success ** cyc.length.astype(float)
        return w

    def chain_arc_weight(self, vw_target: np.ndarray | float, position: int) -> np.ndarray | float:
        """Weight of giving to recipient(s) at 1-based ``position`` of a chain."""
        return vw_target * (self.p_success ** position if self.p_success < 1 else 1.0)

    def chain_weight(self, pool: Pool, chain: tuple) -> float:
        vw = self.vertex_weights(pool)
        return float(sum(self.chain_arc_weight(vw[v], k + 1) for k, v in enumerate(chain[1:])))

    def evaluate(self, pool: Pool, cycles: list, chains: list) -> float:
        vw = self.vertex_weights(pool)
        p = self.p_success
        val = 0.0
        for c in cycles:
            val += float(sum(vw[v] for v in c)) * (p ** len(c) if p < 1 else 1.0)
        for ch in chains:
            val += self.chain_weight(pool, ch)
        return val


MAX_TRANSPLANTS = Objective()
