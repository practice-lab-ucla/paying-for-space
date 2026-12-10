"""Table I: computation time of the central allocation and of the agents for N = 3, 4, 5.

    python scripts/run_scalability.py --N 3 4 5

Scenario:
  * agents start at x = 40 m with y evenly spaced in [2, -2] m and land at x = -40 m on the
    mirrored lateral position (agent i: y -> -y), all at rest;
  * landing times T_i = 16 + 2 (N - i + 1) s (i = 1..N) -> N = 3 gives 22 / 20 / 18 s as in the paper;
  * truthful reports, unit Q scaling, full method (P4).
"central time" = wall-clock of the whole allocation (Stage 1, Stage 2, reconciled solve and the
N leave-one-out re-solves for the VCG transfers, i.e. N^2 + 2N + 2 central NLP calls).
"agent time"   = wall-clock of one agent's decentralized solve, averaged over agents.
Absolute numbers depend on the machine and its load; run sequentially on an idle machine.
"""

import argparse
import json
import os

import matplotlib
import numpy as np

matplotlib.use("Agg")

from pfs.experiment import Scenario, run_closed_loop  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def scenario(N):
    ys = np.linspace(2.0, -2.0, N)
    x0s = [[40.0, float(y), 0.0, 0.0] for y in ys]
    goals = [[-40.0, float(-y), 0.0, 0.0] for y in ys]
    landing = {
        i: 18.0 + 2.0 * (N - 1 - i) for i in range(N)
    }  # 0-based i; N=3 -> 22, 20, 18
    return Scenario(x0s, goals, None, landing_times=landing, variant="P4")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, nargs="+", default=[3, 4, 5])
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "scalability"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for N in a.N:
        sc = scenario(N)
        res = run_closed_loop(
            sc, tag=f"scal_N{N}", results_dir=os.path.join(a.out, "planner_plots")
        )
        row = {
            "N": N,
            "central_time_s": res["central_runtime_s"],
            "agent_time_total_s": res["agent_runtime_s"],
            "agent_time_per_agent_s": res["agent_runtime_s"] / N,
            "central_nlp_calls": N * N + 2 * N + 2,
            "landing_times_s": sc.landing_times,
            "agent_min_pairwise_dist": res["agent_min_pairwise_dist"],
        }
        rows.append(row)
        with open(os.path.join(a.out, f"scalability_N{N}.json"), "w") as f:
            json.dump(row, f, indent=2, default=str)
        print(row, flush=True)
    lines = [
        "| N | central time (s) | agent time (s, per agent) | agent time (s, all agents) | central NLP calls |",
        "|---:|---:|---:|---:|---:|",
    ]
    lines += [
        f"| {r['N']} | {r['central_time_s']:.2f} | {r['agent_time_per_agent_s']:.2f} | "
        f"{r['agent_time_total_s']:.2f} | {r['central_nlp_calls']} |"
        for r in rows
    ]
    lines += [
        "",
        "Paper (Table I): N=3: 147.08 / 2.26;  N=4: 347.4 / 2.30;  N=5: 924 / 2.34",
    ]
    with open(os.path.join(a.out, "table1.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
