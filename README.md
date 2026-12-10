# Paying for Space: Incentive-Aware Motion Planning for Multi-Agent Collision Avoidance

Code and data accompanying

> D. Chakrabarti and A. Dixit, "Paying for Space: Incentive-Aware Motion Planning for Multi-Agent
> Collision Avoidance," *IEEE Conference on Decision and Control (CDC)*, 2026. [arXiv:2609.23256](https://arxiv.org/abs/2609.23256)

A central planner allocates time-varying, collision-free airspace corridors to aircraft whose cost
preferences are private, and charges each one a VCG (Clarke-pivot) transfer so that truthful reporting
is in its interest. The pipeline has three stages: (1) a centralized trajectory optimization,
(2) pairwise halfspace corridors whose split between two agents is set by mixing variables
mu_ij in [0, 1] (reconciled as mu_ij <- (mu_ij + 1 - mu_ji) / 2), and (3) a final corridor-constrained solve
plus leave-one-out re-solves for the payments. Each agent then plans its own trajectory inside its corridor.

This repository regenerates every figure and table of the paper and ships the raw Monte Carlo outputs
behind Table II.

---

## Installation

```bash
git clone <repository-url> paying-for-space && cd paying-for-space
python3.10 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt   # pinned versions used for the paper
pip install -e .                  # installs the pfs package
```

All optimization problems are solved with CasADi/IPOPT (bundled in the `casadi` wheel) and CVXPY/OSQP.
The results were produced with Python 3.10.12 on Ubuntu 22.04 with the versions pinned in `requirements.txt`.

## Reproducing the paper

| Paper item | Command | Time | Reproduction |
|---|---|---|---|
| Table II, Delta-u (Sec. IV-C) | `python scripts/analyze_mc.py --source archive` | seconds | exact, from the archived raw outputs |
| Monte Carlo campaign (re-run) | `python scripts/run_mc.py --variants P2 P3 P4 --max-parallel 16` | ~3 h | completed trials identical to the archived outputs |
| Figs. 2, 3, 4 (nominal scenario) | `python scripts/make_paper_figs.py` | ~15 min | Figs. 3 and 4 pixel-identical; Fig. 2 frame-identical |
| Table I (scalability) | `python scripts/run_scalability.py --N 3 4 5` | ~1 h | wall-clock times depend on the machine |

`scripts/make_all.sh` runs everything in order. Reference outputs are committed under
`results/analysis/` and `results/scalability/`.

### Monte Carlo study (Table II, Delta-u)

`pfs.sampling.sample_configs(120, seed=42)` regenerates the paper's 120 scenarios exactly. Each trial runs
a truthful and a misreport closed loop (one agent reports lambda * (Q, Qf, R), lambda = 100) for three variants:

| Variant | Stage 1 | Corridor | Payment computed from | Agent problem |
|---|---|---|---|---|
| P1 | as P4 | as P4 | none (evaluated on the P4 runs, utility = -cost) | as P4 |
| P2 | centralized solve | none | Stage-1 solution | track the Stage-1 reference, no corridor |
| P3 | yes | mu = 0.5 fixed | reconciled corridor solve | stay in the corridor |
| P4 (proposed) | yes | mu optimized, then reconciled | reconciled corridor solve | stay in the corridor |

Some trials end with an infeasible IPOPT solve; statistics are computed over the trials that succeeded for
every variant being compared.

**Table II: average social valuation (x1e8)**

| Reporting | P2 | P3 | P4 (proposed) |
|---|---:|---:|---:|
| Truthful | -3.30854 | -3.30907 | **-3.30782** |
| Misreport | -3.34310 | -3.34105 | **-3.33867** |

**Delta-u = u(truth) - u(misreport) of the misreporting agent, mean over successful P4 trials**

| P1 (no transfer) | P4 (with VCG transfer) |
|---:|---:|
| -2.41e5 | 2.74e6 |

Both tables are reproduced exactly from the raw outputs in `data/archive_apr2026`. P4 attains the highest
social valuation under both truthful and misreported preferences, and the transfer makes misreporting
unprofitable on average (P4), whereas without it misreporting pays (P1).

**Re-running the campaign**: `scripts/verify_rerun.py` compares each trial completed by `run_mc.py` with its
archived output. In our re-run, all 231 compared trials agree to a maximum relative difference of 0.0 (costs,
valuations, payments, utilities and distances; run times excluded).

**Safety**: P3 and P4 keep every pair of agents at least 2r = 0.6 m apart in every trial. P2, which has
no corridors, violates the separation in 11 (truthful) and 12 (misreport) of its trials.

### Nominal scenario (Figs. 2-4)

`scripts/make_paper_figs.py` runs the frozen research code in `paper_figs_apr2026/`, which is the code exactly
as it was when the figures were generated (see the README in that folder), and compares the output with the
published images in `data/paper_figures/`:

| Figure | Output | Agreement |
|---|---|---|
| Fig. 2, motion snapshots | `results/paper_figs/fig2_panel{1..4}.png` (frames 0, 67, 119, 198 of the animation) | same frames; the published panels are cropped screen captures |
| Fig. 3, corridor of agent 3 | `results/paper_figs/fig3_agent3_corridor.png` | pixel-identical |
| Fig. 4, mixing variables mu_ij | `results/paper_figs/fig4_mu.png` | pixel-identical |

### Scalability (Table I)

`scripts/run_scalability.py` places N agents at x = 40 m, spread evenly in y over [-2, 2] m, with mirrored goals and
landing times 18 + 2(N - 1 - i) s. Our run, on a shared 32-core machine:

| N | Central time (s), ours / paper | Agent time per agent (s), ours / paper |
|---:|---:|---:|
| 3 | 187 / 147 | 3.24 / 2.26 |
| 4 | 471 / 347 | 3.08 / 2.30 |
| 5 | 1355 / 924 | 2.96 / 2.34 |

Absolute times depend on hardware and load.

---

## Repository layout

```
pfs/                         the method
  central_planner.py         Stages 1-3, halfspace corridors, mu reconciliation, VCG payments
  agent.py                   decentralized agent problem inside the allocated corridor
  experiment.py              closed loop: allocation with reported weights, execution and evaluation
                             with true weights; truthful-vs-misreport trial
  sampling.py                Monte Carlo scenario sampler (seed 42 gives the paper's trials)
  dynamics.py, utils.py      dynamics and CasADi helpers
scripts/
  run_mc.py, mc_one.py       Monte Carlo campaign (parallel, resumable)
  verify_rerun.py            trial-by-trial comparison of a re-run with the archive
  analyze_mc.py              Table II, Delta-u, safety and run-time statistics
  make_paper_figs.py         Figs. 2-4 with the frozen code, checked against the published images
  run_scalability.py         Table I
  make_all.sh                everything above
paper_figs_apr2026/          frozen code that generated Figs. 2-4 (kept unmodified)
data/archive_apr2026/        raw Monte Carlo outputs behind the paper
data/paper_figures/          published figure images (reference for make_paper_figs.py)
results/                     committed reference outputs (analysis, scalability)
pyproject.toml               package metadata and lint configuration
requirements.txt             pinned environment used for the paper
```

## Citation

```bibtex
@inproceedings{chakrabarti2026paying,
  title     = {Paying for Space: Incentive-Aware Motion Planning for Multi-Agent Collision Avoidance},
  author    = {Chakrabarti, Debajyoti and Dixit, Anushri},
  booktitle = {IEEE Conference on Decision and Control (CDC)},
  year      = {2026},
  note      = {arXiv:2609.23256}
}
```

## License

Released under the MIT License; see [LICENSE](LICENSE).
