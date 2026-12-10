"""Run ONE Monte Carlo trial (truthful + misreport) for one variant and write its summary JSON.

    python scripts/mc_one.py --variant P4 --run-id 3 --out results/mc/P4

The scenario is regenerated from (--seed, --num-runs) exactly as in the paper campaign
(seed 42, 120 runs). On solver failure a JSON with "status": "failure" is written instead.
"""

import argparse
import json
import os
import traceback

import matplotlib

matplotlib.use("Agg")

from pfs.experiment import Scenario, truth_vs_lie
from pfs.sampling import sample_configs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["P2", "P3", "P4"], required=True)
    ap.add_argument("--run-id", type=int, required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--num-runs", type=int, default=120)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    cfg = sample_configs(a.num_runs, a.seed)[a.run_id]
    os.makedirs(a.out, exist_ok=True)
    out_path = os.path.join(a.out, f"run_{a.run_id:04d}_summary.json")
    sc = Scenario(
        cfg["x0s"], cfg["goals"], cfg["Q_factor"], landing_times=None, variant=a.variant
    )
    try:
        summary = truth_vs_lie(
            sc, cfg["lieid"], run_id=a.run_id, results_dir=os.path.join(a.out, "plots")
        )
        summary["status"] = "success"
    except Exception as e:  # solver failure -> trial is discarded (as in the paper)
        traceback.print_exc()
        summary = {
            "run_id": a.run_id,
            "variant": a.variant,
            "status": "failure",
            "error": f"{type(e).__name__}: {e}",
            "start_state": cfg["x0s"],
            "end_state": cfg["goals"],
            "Q_factor": cfg["Q_factor"],
            "lieid": cfg["lieid"],
        }
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[saved summary] {out_path} ({summary['status']})")


if __name__ == "__main__":
    main()
