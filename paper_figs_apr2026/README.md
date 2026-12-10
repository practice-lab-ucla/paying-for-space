# Code that produced the paper's nominal figures (Figs. 2, 3, 4)

This folder is the original research code **exactly as it stood on 2 Apr 2026 at about 14:13**, recovered from
VS Code's local file history. Running it regenerates Fig. 3 and Fig. 4 of the paper **pixel-for-pixel**, and the
four Fig. 2 panels as frames of the truthful-case animation (the paper's panels are screen captures of those frames).

Do not edit these files: they are kept as a frozen record. `scripts/make_paper_figs.py` runs them in a scratch copy.

| file | source | saved |
|---|---|---|
| `run_experiments.py` | `bilevel_optv1/run_experiments.py` (VS Code history `57f45db7/nyR9.py`) | 2026-04-02 13:53:49 |
| `central_planner.py` | `bilevel_optv1/central_planner.py` (history `67156751/KtXY.py`) | 2026-04-02 12:45:31 |
| `agent.py` | `bilevel_optv1/agent.py` (history `-63c54c/sHCL.py`) | 2026-04-02 03:20:05 |
| `config.yaml` | `bilevel_optv1/config.yaml` (history `-7f3a1e8f/mJZ6.yaml`, identical to the file on disk) | 2026-04-02 04:06:59 |
| `dynamics.py`, `utils.py` | `bilevel_optv1/` (never edited after 27 Mar 2026) | |

The figures are from the **truthful** run (`E2_truth_mu_xy.png`, `results/E2_truth/agent3_halfspace3d_*.png`,
`agent_states_E2_truth.gif`). The settings in force:

* x0 = (40, 2), (40.2, 0), (40, -2); goals = (-40, -2), (-40.2, 0), (-40, 2)
* landing times 24 / 22 / 20 s (`T = 18 + 2(3 - j)`)
* Q = 100 diag(22.5, 22, 60, 60), Qf = 1000 diag(22.5, 22, 60, 60), R = 10 diag(0.1, 0.1)
* the same script also runs a misreport case (agent 3, lambda = 100 on Q and Qf, R not scaled); it is not used in the figures.
