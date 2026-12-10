# Monte Carlo analysis  (source = archive)

| variant | successful trials |
|---|---:|
| P2 | 75 |
| P3 | 92 |
| P4 | 80 |

## Table II: average social valuation (x1e8) over the 72 trials common to P2, P3, P4

| reporting | P2 | P3 | P4 (ours) |
|---|---:|---:|---:|
| Truthful | -3.30854 | -3.30907 | **-3.30782** |
| Misreport | -3.34310 | -3.34105 | **-3.33867** |

Paper: Truthful -3.30854 / -3.30907 / **-3.30782**; Misreport -3.3431 / -3.34105 / **-3.33867**

## Delta u = u_truth - u_misreport of the misreporting agent (80 successful P4 trials)

| | mean | median | std | min | max | fraction < 0 |
|---|---:|---:|---:|---:|---:|---:|
| P1 | -2.405e+05 | -11.29 | 7.061e+06 | -2.711e+07 | 2.861e+07 | 0.59 |
| P4 | 2.737e+06 | -0.001082 | 1.944e+07 | -2.75e+07 | 1.014e+08 | 0.61 |

Paper: mean Delta u(P1) = -2.4e5, mean Delta u(P4) = 2.74e6

## Safety: minimum pairwise distance of the executed (agent-level) trajectories (2r = 0.6 m)

| variant | case | min over trials | trials with d_min < 0.6 - 1e-3 |
|---|---|---:|---:|
| P2 | truth | 0.4543 | 11 |
| P2 | lie | 0.5105 | 12 |
| P3 | truth | 0.6000 | 0 |
| P3 | lie | 0.6000 | 0 |
| P4 | truth | 0.6000 | 0 |
| P4 | lie | 0.6000 | 0 |

## Runtime per closed-loop solve (truthful case), seconds

| variant | central mean | agent mean |
|---|---:|---:|
| P2 | 578.6 | 17.34 |
| P3 | 580.2 | 26.03 |
| P4 | 379.4 | 20.32 |
