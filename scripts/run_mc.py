"""Run a Monte Carlo campaign for one or more variants (paper: seed 42, 120 trials, P2/P3/P4).

    python scripts/run_mc.py --variants P2 P3 P4 --max-parallel 16
    python scripts/run_mc.py --variants P4 --runs 3 4 5          # a subset

Each trial runs in its own subprocess (log in <out>/<variant>/logs). Finished trials are
skipped, so the command can be re-issued to resume. Afterwards run scripts/analyze_mc.py.
"""

import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run_one(variant, rid, args):
    out = os.path.join(args.out, variant)
    if (
        os.path.exists(os.path.join(out, f"run_{rid:04d}_summary.json"))
        and not args.force
    ):
        return variant, rid, "skipped"
    os.makedirs(os.path.join(out, "logs"), exist_ok=True)
    cmd = [
        sys.executable,
        os.path.join(ROOT, "scripts", "mc_one.py"),
        "--variant",
        variant,
        "--run-id",
        str(rid),
        "--seed",
        str(args.seed),
        "--num-runs",
        str(args.num_runs),
        "--out",
        out,
    ]
    t0 = time.time()
    with open(os.path.join(out, "logs", f"run_{rid:04d}.log"), "w") as log:
        rc = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)
    print(
        f"[done] {variant} run {rid:04d} rc={rc} ({time.time() - t0:.0f}s)", flush=True
    )
    return variant, rid, rc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=["P2", "P3", "P4"])
    ap.add_argument("--num-runs", type=int, default=120)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--runs", type=int, nargs="*", default=None, help="subset of run ids"
    )
    ap.add_argument("--max-parallel", type=int, default=8)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "mc"))
    ap.add_argument(
        "--force", action="store_true", help="re-run trials that already have a JSON"
    )
    args = ap.parse_args()
    ids = args.runs if args.runs else list(range(args.num_runs))
    jobs = [(v, i) for i in ids for v in args.variants]
    with ThreadPoolExecutor(args.max_parallel) as ex:
        list(ex.map(lambda j: run_one(j[0], j[1], args), jobs))


if __name__ == "__main__":
    main()
