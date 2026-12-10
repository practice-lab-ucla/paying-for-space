"""Compare re-run Monte Carlo trials (scripts/run_mc.py) with the archived outputs in data/archive_apr2026.

    python scripts/verify_rerun.py --rerun results/mc

For every (variant, run_id) completed in the re-run and present in the archive, all cost / valuation /
utility / payment / distance fields are compared (run times are ignored). A field matches if
    |rerun - archive| <= rtol * max(1, |archive|).
"""

import argparse
import glob
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARCHIVE = os.path.join(ROOT, "data", "archive_apr2026")
FIELDS = [
    "agent_costs",
    "agent_vals",
    "agent_utils",
    "agent_payments",
    "central_costs",
    "central_vals",
    "central_utils",
    "central_min_pairwise_dist",
    "agent_min_pairwise_dist",
    "central_pairwise_mins",
    "agent_pairwise_mins",
]


def flat(s):
    out = {}
    for pre in ("truth", "lie"):
        for f in FIELDS:
            v = s[f"{pre}_{f}"]
            if isinstance(v, dict):
                for k, x in v.items():
                    out[f"{pre}_{f}.{k}"] = float(x)
            else:
                out[f"{pre}_{f}"] = float(v)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rerun", default=os.path.join(ROOT, "results", "mc"))
    ap.add_argument("--rtol", type=float, default=1e-6)
    a = ap.parse_args()
    counts = {"match": 0, "mismatch": 0}
    worst = (0.0, "")
    for var in ("P2", "P3", "P4"):
        for p in sorted(glob.glob(os.path.join(a.rerun, var, "run_*_summary.json"))):
            s = json.load(open(p))
            if s.get("status", "success") != "success":
                continue
            rid = int(s["run_id"])
            ap_ = os.path.join(ARCHIVE, var, "runs", f"run_{rid:04d}_summary.json")
            if not os.path.exists(ap_):
                continue
            fr, fa = flat(s), flat(json.load(open(ap_)))
            rel = {k: abs(fr[k] - fa[k]) / max(1.0, abs(fa[k])) for k in fa}
            k_max = max(rel, key=rel.get)
            ok = rel[k_max] <= a.rtol
            counts["match" if ok else "mismatch"] += 1
            worst = max(worst, (rel[k_max], f"{var} run {rid} {k_max}"))
            print(
                f"{var} run {rid:4d}: {'match' if ok else 'MISMATCH':9s} max rel diff {rel[k_max]:.2e} ({k_max})"
            )
    print(
        f"\ncompared trials: {counts['match'] + counts['mismatch']}   match: {counts['match']}   "
        f"mismatch: {counts['mismatch']}"
    )
    print(f"largest relative deviation: {worst[0]:.3e} {worst[1]}")


if __name__ == "__main__":
    main()
