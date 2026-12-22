# Kidney Exchange Optimizer

[![tests](https://github.com/AbdurRafey237/kidney-exchange-optimizer/actions/workflows/tests.yml/badge.svg)](https://github.com/AbdurRafey237/kidney-exchange-optimizer/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)

**Provably optimal matching for kidney paired donation, calibrated to Pakistan.**

**Live demo:** [silsila-kidney-exchange.vercel.app](https://silsila-kidney-exchange.vercel.app) — watch the
exact solver build, bound and prove a plan step by step, right in your browser (source in [`web/`](web/)).

Many patients with kidney failure have a relative who is willing to donate but is medically
incompatible: wrong blood group, or antibodies that would reject the kidney. In a **kidney
exchange**, such pairs swap donors. Two families can swap, three can form a ring, and an altruistic
donor can start a chain. This repository decides *which* swaps to perform so that the most patients
receive a kidney, and **proves that no better plan exists**.

Allowing only 2-way swaps makes this a matching problem, and allowing rings of any length makes it
an assignment problem. Both are solvable in polynomial time. Hospitals cap rings at 3 people,
because every operation in a ring happens on the same day, and that cap makes the problem
**NP-hard**. The solver here still returns proven optima in seconds on realistic pools.

> Course project, *Design & Analysis of Algorithms* (complex real-world engineering problem). The report, presentation,
> and our research notes ([`Research&Notes.docx`](docs/Research%26Notes.docx)) are in [`docs/`](docs).

---

## Highlights

| | |
|---|---|
| **Exact solver** | *Price-and-fix*: vectorised bounded-cycle enumeration → column generation on the cycle-formulation LP → LP-duality reduced-cost fixing → small MIP (HiGHS). Altruist chains use the position-indexed PICEF model. |
| **Speed** | Proven optimum on all 73 PrefLib benchmark pools (16–2,048 pairs). Median **0.96 s** at 512 pairs, against **430 s** for the same model given whole to HiGHS (about 300× faster). **25 s** at 2,048 pairs (30 million candidate cycles), peak memory 2.2 GB. |
| **Certificates** | Edmonds' matching (2-way optimum) ≤ OPT ≤ Hungarian cycle cover (unbounded rings). Both are polynomial; on pools of 512+ pairs they agree to within 0.03 %. |
| **Fast heuristics** | Enumeration-free online greedy (0.18 s at 2,048 pairs), scarcity greedy with a proven 1/3 guarantee, and 1-out/2-in local search (≥ 95 % of optimum). |
| **Stakeholder levers** | Cycle cap `L`, chain cap `K`, fairness weight `β` for highly sensitised patients, failure-aware success probability `p`. |
| **Pakistan model** | Pakistani blood-group frequencies (B > O > A > AB) and Mendelian inheritance for the related donors that Pakistani law requires. |
| **Tested** | 277 tests. Every solver is checked against independent brute force, including an exponential dynamic-programming oracle. |

<p align="center">
  <img src="figures/slide_runtime.png" width="49%" alt="Runtime of each algorithm by pool size">
  <img src="figures/slide_quality.png" width="49%" alt="Solution quality of each fast method relative to the proven optimum">
</p>

## Installation

Python 3.10 or newer.

```bash
git clone https://github.com/AbdurRafey237/kidney-exchange-optimizer.git
cd kidney-exchange-optimizer
pip install -e ".[dev]"        # or: pip install -r requirements.txt
```

The dependencies are NumPy, SciPy (HiGHS solver, assignment), NetworkX (Edmonds' blossom) and pandas.
Matplotlib and pytest are needed only for figures and tests.

## Quick start

```bash
python -m kidney_exchange demo                     # 60-second tour on a Pakistani pool
```

```text
  2-way swaps only          :  64 transplants  (0.03s, optimal)
  2- and 3-way swaps        :  84 transplants  (0.09s, optimal)
  + altruist chains (<=3)   : 106 transplants  (2.75s, optimal)
  online greedy (L=3)       :  72 transplants  (0.003s)
  upper bound (any cycles)  : 88
```

Solve a single pool:

```bash
# generated Pakistani pool: 200 pairs, 10 altruists, chains of up to 3, print every exchange
python -m kidney_exchange solve --generate 200 --ndds 10 --pop PK --K 3 --show

# a bundled PrefLib benchmark pool, every algorithm side by side
python -m kidney_exchange solve --preflib data/preflib_small/00036-00000151.wmd --method all

# fairness and failure-aware planning, plan written to JSON
python -m kidney_exchange solve --generate 300 --pop PK --beta 1 --p-success 0.8 --json plan.json
```

| Option | Meaning |
|---|---|
| `--L` | maximum cycle length (default 3) |
| `--K` | maximum chain length; 0 disables chains |
| `--method` | `exact` (default), `greedy`, `ls`, `online`, `matching`, `cf` (full model, slow) or `all` |
| `--beta` | extra weight for highly sensitised patients (cPRA ≥ 0.8) |
| `--p-success` | probability that each planned transplant survives the final crossmatch |
| `--pop` | `PK` (related donors), `PK_UNRELATED` or `US` (PrefLib model) for generated pools |
| `--time-limit` | seconds |

After `pip install -e .` the same commands are available as `kidney-exchange solve ...`.

### As a library

```python
from kidney_exchange import generate_pool, solve_exact, Objective, validate

pool = generate_pool(250, n_ndds=12, pop="PK", seed=1)
plan = solve_exact(pool, L=3, K=3, obj=Objective(beta=1.0))
validate(pool, plan, max_cycle=3, max_chain=3)    # independent feasibility check
print(plan.summary())                             # transplants, cycles, chains, bound, runtime
print(plan.cycles[:5], plan.chains[:2])
```

## How it works

```text
 data ──► graph ──► enumerate ──► price-and-fix ──► validate ──► simulate
 PrefLib   bit matrix  canonical     column generation   independent  failures,
 or PK     + Tarjan    2/3-cycles    + duality fixing    checker      3-year arrivals
 generator SCC prune   (vectorised)  + PICEF + MIP
                    │                      ▲
                    └─► bounds ─► heuristics (baselines, certified by the bounds)
```

1. **Enumeration.** Every cycle is reported once, starting at its smallest vertex. For `L ≤ 3` the
   3-cycles through a start vertex `s` are the true cells of the Boolean sub-matrix
   `A[out(s), in(s)]`, so 30 million cycles enumerate in about a second.
2. **Column generation.** The LP relaxation starts from a small set of cycles. Dual prices identify
   the cycles worth adding, and pricing is one vectorised pass over the stored cycles.
3. **Certificate.** For any plan that uses cycle `c`, value ≤ z_LP + reduced-cost(c). The cycles
   with negative reduced cost therefore cannot help, and a small MIP over the remaining tight
   columns finds a plan whose value equals the LP bound, which proves it optimal.

The report gives the proofs: canonical enumeration, model correctness, the column-generation
optimum, the fixing certificate, the 1/3 guarantee for greedy, and NP-hardness by reduction from
3-dimensional matching.

## Results

| Finding | Value |
|---|---|
| Exact solve at 512 / 1,024 / 2,048 pairs (median) | 0.96 s / 5.7 s / 25 s |
| Full cycle formulation in HiGHS at 512 pairs (median of 3) | 430 s |
| Greedy + local search, worst size | 95.2 % of optimum |
| 2-way swaps only, 64-pair pools | 77 % of optimum |
| Pakistan (200-pair pool): patients with a willing relative who get a kidney | 53 % directly, 87 % with an optimal exchange |
| Fairness weight β = 0.25 | +19 % transplants for highly sensitised patients, no measurable loss overall |
| Failure-aware planning at 30 % arc failure | +14 % transplants that actually happen |
| Matching weekly instead of quarterly (3-year simulation) | same transplants, mean wait 9.4 instead of 13.4 weeks |

Raw per-run results are in [`results/`](results) and every figure in [`figures/`](figures).

## Reproducing the experiments

```bash
python scripts/fetch_preflib.py              # PrefLib 00036 kidney benchmark (192 MB) into data/preflib
python experiments/e1_scaling.py             # E1: 73 pools, 16-2,048 pairs, six algorithms
SEEDS=20 bash experiments/run_generated.sh   # E2-E7, E9, E10 on generated and benchmark pools
python experiments/e8_memory.py              # E8: peak memory per algorithm
python experiments/e10b_cf512.py 3           # E10 at 512 pairs (about 8 min per pool)
python experiments/make_figures.py           # figures/ and results/summary.json
python experiments/export_numbers.py         # every number quoted in the report
```

Every experiment is seeded and resumable. Without the download, experiments use the bundled sample
in `data/preflib_small` (45 pools of up to 256 pairs). The report's experiments used 20 seeds,
except fairness (E4) and failure (E5), which used 10.

## Tests

```bash
python -m pytest -q          # 277 tests, about 25 s
```

The suite checks the solvers in several independent ways:

- an exponential bitmask-DP oracle against the ILP and the exact solver, on random instances with
  cycles, chains and all three objectives;
- the enumerators against brute force over all ordered tuples, for L up to 5;
- the iterative Tarjan SCC against SciPy;
- price-and-fix against the full model, and PICEF against explicitly enumerated chains;
- Edmonds' matching against the ILP with L = 2, and the bound sandwich;
- the 1/3 guarantee of greedy;
- the PrefLib parser against the dataset's own metadata, and the generator against PrefLib's density;
- the classroom example (2, 3 and 6 transplants).

## Repository layout

```
kidney_exchange/
  model.py          Pool / Solution data model, ABO table, independent validator
  generator.py      Saidman (US) and Pakistan population models
  io_preflib.py     PrefLib 00036 loader with .npz cache
  graph.py          CSR, iterative Tarjan SCC, BFS, cycle-arc pruning
  enumerate.py      bounded cycle enumeration (vectorised for L <= 3, pruned DFS for L >= 4), chains
  objective.py      max-transplants, fairness (beta), failure-aware (p)
  solvers/
    pricefix.py     exact solver: column generation + reduced-cost fixing + MIP
    ilp.py          cycle formulation + PICEF (also the full-model baseline)
    greedy.py       scarcity greedy, local search, online greedy
    bounds.py       Edmonds matching (L = 2) and Hungarian cycle cover (L = infinity)
    oracle.py       bitmask-DP oracle and brute-force enumerators (tests)
  __main__.py       command-line interface
tests/              pytest suite
experiments/        experiment drivers E1-E10, figures, number export
scripts/            benchmark download
data/preflib_small/ bundled PrefLib sample (pools of up to 256 pairs)
results/            raw CSV results, summary.json, numbers.json
figures/            report figures (PDF) and presentation figures (PNG)
docs/               report (PDF + LaTeX source), presentation, classroom kit, research notes
```

## Data

- **PrefLib 00036 (Kidney)**, from Dickerson, Procaccia & Sandholm (AAMAS 2012). It contains 293
  benchmark pools generated with the clinically calibrated Saidman et al. (2006) model. Patient-level
  kidney-exchange data are confidential, so this is the field's standard benchmark.
- **Pakistan model.** Blood-group frequencies come from Pakistani blood donors (Islamabad and
  Rawalpindi: B 34.8 %, O 31.0 %, A 24.2 %, AB 9.9 %). Donor relationships follow a PKLI Lahore
  study (siblings about 35 %, spouses about 24 %). The blood groups of related donors are sampled
  genetically, with Hardy–Weinberg alleles passed down Mendelian lines.

## Limitations

Pakistan has no public kidney-exchange registry yet, so the Pakistani pools are generated from
published statistics, not real patients. HLA sharing between relatives is not modelled, and plans
are not re-optimised after a failure. The exact method is exponential in the worst case: its speed
relies on the very tight LP relaxation. Read every number as decision support for a programme,
not as a clinical prediction.

## References

- D. J. Abraham, A. Blum, T. Sandholm. *Clearing algorithms for barter exchange markets.* ACM EC 2007.
- J. P. Dickerson, D. F. Manlove, B. Plaut, T. Sandholm, J. Trimble. *Position-indexed formulations for kidney exchange.* ACM EC 2016.
- S. L. Saidman et al. *Increasing the opportunity of live kidney donation by matching for two- and three-way exchanges.* Transplantation 2006.
- N. Mattei, T. Walsh. *PrefLib: a library for preferences.* ADT 2013.

The full bibliography is in the [report](docs/report.pdf).

## License

[MIT](LICENSE) © 2026 Abdur Rafey
