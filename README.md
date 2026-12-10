# Paying for Space

[![arXiv](https://img.shields.io/badge/arXiv-2609.23256-b31b1b.svg)](https://arxiv.org/abs/2609.23256)
[![Python 3.10](https://img.shields.io/badge/python-3.10-blue.svg)](https://www.python.org/downloads/release/python-31012/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Official implementation of **Paying for Space: Incentive-Aware Motion Planning for Multi-Agent Collision Avoidance**
([paper](https://arxiv.org/pdf/2609.23256)), Debajyoti Chakrabarti and Anushri Dixit, IEEE Conference on Decision
and Control (CDC) 2026.

**Paying for Space** is an **incentive-aware airspace allocation** framework for Advanced Air Mobility. A central
planner allocates time-varying, collision-free corridors to aircraft whose cost preferences are private, and charges
each aircraft a VCG (Clarke-pivot) transfer so that reporting its true preferences is in its own interest. Each
aircraft then plans its own trajectory inside its assigned corridor.

![Overview of the incentive-aware airspace allocation](assets/overview.png)

The repository includes scripts to reproduce all tables and figures in the paper.

## Contents

- [Method](#method)
- [Installation](#installation)
- [Usage](#usage)
- [Results](#results)
- [Citation](#citation)

## Method

Each agent $i \in \{1,\dots,N\}$ follows the dynamics $x_{i,k+1} = A_i x_{i,k} + B_i u_{i,k}$ and has private
preferences $\theta_i = (Q_i, Q_{f,i}, R_i)$, of which it reports $\tilde\theta_i$. Its trajectory cost is

$$
J_i(X_i, U_i, \theta_i) = \sum_{k=0}^{T-1} \Big( \lVert x_{i,k} - x_i^{\mathrm{goal}} \rVert_{Q_i}^2 + \lVert u_{i,k} \rVert_{R_i}^2 \Big) + \lVert x_{i,T} - x_i^{\mathrm{goal}} \rVert_{Q_{f,i}}^2 .
$$

**VCG in cost form.** The planner selects the allocation that minimizes the reported social cost, and agent $i$
pays the Clarke-pivot transfer

$$
y^\star(\tilde\theta) \in \arg\min_{y \in \mathcal{Y}} \sum_{i=1}^{N} J_i(y, \tilde\theta_i), \qquad
t_i(\tilde\theta) = \sum_{j \neq i} J_j\big(y^\star(\tilde\theta), \tilde\theta_j\big) - \min_{y \in \mathcal{Y}_{-i}} \sum_{j \neq i} J_j(y, \tilde\theta_j),
$$

so that its realized utility is $u_i = -J_i\big(y^\star(\tilde\theta), \theta_i\big) - t_i(\tilde\theta)$.

**Corridors.** For every pair of agents $(i, j)$ and time step $k$, with positions $p_{i,k} = C x_{i,k}$, define
the unit normals and anchors

$$
a_{i|j,k} = \frac{p_{j,k} - p_{i,k}}{\lVert p_{j,k} - p_{i,k} \rVert_2}, \quad a_{j|i,k} = -a_{i|j,k}, \qquad
b_{i|j,k} = a_{i|j,k}^\top p_{j,k}, \quad b_{j|i,k} = a_{j|i,k}^\top p_{i,k} .
$$

The location of the separating halfspace between the two agents is set by a mixing variable $\mu_{ij,k} \in [0, 1]$:

$$
a_{i|j,k}^\top p_{i,k} \le \mu_{ij,k}\, b_{i|j,k} - (1 - \mu_{ij,k})\, b_{j|i,k} - r,
\qquad \mu_{ij,k} + \mu_{ji,k} = 1, \quad \mu_{ii,k} = 0 .
$$

Stacking the constraints over $j \neq i$ gives each agent a convex corridor

$$
\tilde{\mathcal{P}}^{\mathrm{free}}_{i,k}(\mu_{i,k}) = \big\{ p \in \mathbb{R}^{n_d} : A_{i,k}\, p \le b_{i,k}(\mu_{i,k}) - r\mathbf{1} \big\},
$$

and whenever the final corridor-constrained problems are feasible, $\lVert p_{j,k} - p_{i,k} \rVert_2 \ge 2r$ for
every pair of agents.

**Three-stage allocation.**

1. **Stage 1:** a centralized trajectory optimization with collision-avoidance constraints gives nominal
   trajectories, from which the pairwise halfspaces are built.
2. **Stage 2:** each agent's corridor problem is solved for its mixing variables $\mu_i$, and each pair is
   reconciled into one split, $\mu^{\mathrm{new}}_{ij,k} = \tfrac{1}{2}\big(\mu_{ij,k} + 1 - \mu_{ji,k}\big)$ and
   $\mu^{\mathrm{new}}_{ji,k} = 1 - \mu^{\mathrm{new}}_{ij,k}$.
3. **Stage 3:** with the corridors fixed, the corridor-constrained problems are solved, and Stages 1-3 are
   repeated without agent $i$ to obtain the transfer $t_i$.

Finally, each agent solves its own optimal control problem inside its corridor, using its **true** preferences
$\theta_i$:

$$
\begin{aligned}
\min_{X_i, U_i} \quad & J_i(X_i, U_i, \theta_i) \\
\text{s.t.} \quad & x_{i,k+1} = A_i x_{i,k} + B_i u_{i,k}, \quad x_{i,k} \in \mathcal{X}, \quad u_{i,k} \in \mathcal{U}, \\
& x_{i,0} = x_i^{\mathrm{init}}, \quad x_{i,k} = x_i^{\mathrm{goal}} \;\; (k \ge T_{\mathrm{landing},i}), \\
& p_{i,k} = C x_{i,k} \in \tilde{\mathcal{P}}^{\mathrm{free}}_{i,k}(\mu^\star_{i,k}) \quad \forall k .
\end{aligned}
$$

Since the transfer $t_i(\tilde\theta)$ does not depend on $(X_i, U_i)$, this problem also maximizes the agent's
utility.

## Installation

Setup has four steps: clone the repository, create a virtual environment, install the dependencies, and install
the package.

### Step 1: Clone the Repository

```bash
git clone https://github.com/practice-lab-ucla/paying-for-space.git
cd paying-for-space
```

### Step 2: Create and Activate a Virtual Environment

The results in the paper were produced with **Python 3.10** on Ubuntu 22.04.

Using `venv` (Linux / macOS):

```bash
python3.10 -m venv .venv
source .venv/bin/activate
```

On Windows (PowerShell):

```powershell
py -3.10 -m venv .venv
.venv\Scripts\Activate.ps1
```

Or using conda:

```bash
conda create -n paying-for-space python=3.10 -y
conda activate paying-for-space
```

### Step 3: Install the Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

`requirements.txt` pins the exact versions used for the paper:

| Package | Version | Used for |
|---|---|---|
| `casadi` | 3.7.0 | nonlinear optimal control problems, solved with IPOPT (bundled in the wheel) |
| `numpy` | 2.2.6 | numerics |
| `scipy` | 1.15.3 | cubic-spline references, matrix exponential |
| `cvxpy` | 1.7.3 | convex sub-problems |
| `osqp` | 1.0.4 | QP solver used through `cvxpy` |
| `matplotlib` | 3.10.6 | figures |
| `pillow` | 11.3.0 | figure comparison |
| `PyYAML` | 6.0.3 | configuration of the figure code in `paper_figs_apr2026/` |
| `networkx`, `plotly`, `ipdb` | 3.3, 6.3.0, 0.13.13 | imported by the figure code in `paper_figs_apr2026/` |

### Step 4: Install the Package

```bash
pip install -e .
python -c "import pfs, casadi; print('pfs', pfs.__version__, '| casadi', casadi.__version__)"
```

Once done, your project folder should look like this:

```text
paying-for-space/
├── pfs/                        # the method
│   ├── central_planner.py      # Stages 1-3, halfspace corridors, mu reconciliation, VCG transfers
│   ├── agent.py                # decentralized agent problem inside the allocated corridor
│   ├── experiment.py           # one closed loop and one truthful-vs-misreport trial
│   ├── sampling.py             # Monte Carlo scenario sampler
│   ├── dynamics.py             # aircraft dynamics
│   └── utils.py                # CasADi helpers
├── scripts/                    # entry points (see Usage)
├── paper_figs_apr2026/         # code that generated Figs. 2-4 (kept unmodified)
├── data/
│   ├── archive_apr2026/        # raw Monte Carlo outputs behind Table II (P2/, P3/, P4/)
│   └── paper_figures/          # published figures, used as references
├── results/                    # reference outputs (analysis/)
├── assets/                     # images for this README
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Usage

All commands are run from the repository root with the virtual environment activated:

```bash
source .venv/bin/activate        # or: conda activate paying-for-space
```

| Paper item | Command | Run time |
|---|---|---|
| Table II and $\Delta u$ | Command 1 | seconds |
| Monte Carlo campaign | Commands 2-3 | ~3 h (16 workers) |
| Figs. 2-4 | Command 4 | ~15 min |
| Table I | Command 5 | ~1 h |

`scripts/make_all.sh` runs all of them in sequence.

### Command 1: Table II and $\Delta u$ from the Raw Outputs

Use `scripts/analyze_mc.py` to compute the average social valuation (Table II), the utility gain from misreporting
$\Delta u$ (Sec. IV-C), safety statistics, and run times from the archived per-trial outputs.

```bash
python scripts/analyze_mc.py --source archive
```

Key arguments:

1. `--source`: `archive` for `data/archive_apr2026`, or a directory written by `scripts/run_mc.py`.
2. `--out`: Output directory (default `results/analysis/<source>`).

Writes `report.md`, `table2.csv`, `delta_u.json`, and bar plots.

### Command 2: Run the Monte Carlo Campaign

Use `scripts/run_mc.py` to run the 120 randomized scenarios of the paper for the ablation variants. Each trial runs a
truthful and a misreport closed loop (one agent reports $\lambda\,(Q, Q_f, R)$ with $\lambda = 100$), in its own
process.

```bash
python scripts/run_mc.py --variants P2 P3 P4 --num-runs 120 --seed 42 --max-parallel 16
```

Key arguments:

1. `--variants`: Variants to run (see the table below).
2. `--num-runs`, `--seed`: Number of scenarios and sampler seed; `120` and `42` give the paper's scenarios.
3. `--runs`: Optional subset of trial indices, e.g. `--runs 3 4 5`.
4. `--max-parallel`: Number of trials run in parallel.
5. `--out`: Output directory (default `results/mc`). Finished trials are skipped, so a campaign can be resumed.

| Variant | Corridor | Transfer computed from | Agent problem |
|---|---|---|---|
| P1 | as P4 | none (utility $= -J_i$) | as P4 |
| P2 | none | Stage-1 solution | track the Stage-1 trajectory |
| P3 | $\mu = 0.5$ fixed | corridor solve | stay in the corridor |
| **P4 (proposed)** | $\mu$ optimized and reconciled | corridor solve | stay in the corridor |

A single trial can also be run directly:

```bash
python scripts/mc_one.py --variant P4 --run-id 3 --out results/mc/P4
```

### Command 3: Compare a Campaign with the Archived Outputs

Use `scripts/verify_rerun.py` to compare every completed trial with its archived output (costs, valuations,
payments, utilities, and distances).

```bash
python scripts/verify_rerun.py --rerun results/mc
```

Key arguments:

1. `--rerun`: Directory written by `scripts/run_mc.py`.
2. `--rtol`: Relative tolerance (default `1e-6`).

### Command 4: Regenerate Figs. 2-4

Use `scripts/make_paper_figs.py` to run the nominal three-agent landing scenario with the code in
`paper_figs_apr2026/` and compare the result with the published figures.

```bash
python scripts/make_paper_figs.py
```

Key arguments:

1. `--check`: Only compare existing outputs in `results/paper_figs/` with `data/paper_figures/`.

Writes `fig2_panel{1..4}.png`, `fig3_agent3_corridor.png`, `fig4_mu.png`, and `check.json` to
`results/paper_figs/`.

### Command 5: Scalability Study (Table I)

Use `scripts/run_scalability.py` to time the central allocation and the agents' decentralized solves for
$N$ agents.

```bash
python scripts/run_scalability.py --N 3 4 5
```

Key arguments:

1. `--N`: Numbers of agents.
2. `--out`: Output directory (default `results/scalability`).

Run it on an otherwise idle machine; wall-clock times depend on the hardware.

## Results

**Table II: average social valuation** $V_{\mathrm{soc}} = -\sum_i J_i(X_i, U_i, \theta_i)$, evaluated with the
true preferences ($\times 10^{8}$)

| Reporting | P2 | P3 | P4 (proposed) |
|---|---:|---:|---:|
| Truthful | -3.30854 | -3.30907 | **-3.30782** |
| Misreport | -3.34310 | -3.34105 | **-3.33867** |

**Utility gain of truthful reporting** for the misreporting agent,
$\Delta u = u_i(\text{truthful}) - u_i(\text{misreport})$ (mean over trials)

| P1 (no transfer) | P4 (with VCG transfer) |
|---:|---:|
| $-2.4 \times 10^{5}$ | $2.74 \times 10^{6}$ |

P4 attains the highest social valuation under both truthful and misreported preferences, and with the VCG transfer
misreporting no longer pays on average. P3 and P4 keep every pair of agents at least $2r = 0.6$ m apart in every
trial.

**Nominal scenario (Figs. 3 and 4)**: corridor allocated to agent 3, and the mixing variables $\mu_{ij}$ over time.

<p align="center">
  <img src="data/paper_figures/fig3_agent3_corridor.png" width="40%">
  <img src="data/paper_figures/fig4_mu.png" width="55%">
</p>

**Table I: computation time** for the nominal landing problem

| $N$ | Central time (s) | Agent time (s) |
|---:|---:|---:|
| 3 | 147.08 | 2.26 |
| 4 | 347.4 | 2.30 |
| 5 | 924 | 2.34 |

Wall-clock times depend on the hardware; `scripts/run_scalability.py` measures them on your machine.

## Citation

If you use this code, please cite:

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

This project is released under the [MIT License](LICENSE).
