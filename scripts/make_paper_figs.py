"""Regenerate the paper's nominal figures (Figs. 2, 3, 4) with the frozen 2 Apr 2026 code and check them
against the published images.

    python scripts/make_paper_figs.py            # ~10-15 min (truthful + misreport runs of the frozen script)
    python scripts/make_paper_figs.py --check    # only re-check existing outputs

Outputs in results/paper_figs/:
  fig4_mu.png                 <- E2_truth_mu_xy.png               (compared pixel-for-pixel with the paper)
  fig3_agent3_corridor.png    <- results/E2_truth/agent3_halfspace3d_*.png   (pixel-for-pixel)
  fig2_panel{1..4}.png        <- frames 0, 67, 119, 198 of agent_states_E2_truth.gif
                                 (the paper's panels are cropped screen captures, so these are compared visually)
  check.json
"""

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "paper_figs_apr2026")
REF = os.path.join(ROOT, "data", "paper_figures")
OUT = os.path.join(ROOT, "results", "paper_figs")
WORK = os.path.join(OUT, "work")
FIG2_FRAMES = (0, 67, 119, 198)


def run():
    shutil.rmtree(WORK, ignore_errors=True)
    os.makedirs(WORK)
    for f in os.listdir(SRC):
        if f != "README.md":
            shutil.copy(os.path.join(SRC, f), WORK)
    env = dict(os.environ, MPLBACKEND="Agg")
    with open(os.path.join(OUT, "run.log"), "w") as log:
        rc = subprocess.call(
            [sys.executable, "run_experiments.py"],
            cwd=WORK,
            stdout=log,
            stderr=log,
            env=env,
        )
    if rc != 0:
        sys.exit(f"frozen script failed (rc={rc}); see {OUT}/run.log")


def collect():
    shutil.copy(
        os.path.join(WORK, "E2_truth_mu_xy.png"), os.path.join(OUT, "fig4_mu.png")
    )
    a3 = sorted(
        glob.glob(os.path.join(WORK, "results", "E2_truth", "agent3_halfspace3d_*.png"))
    )[-1]
    shutil.copy(a3, os.path.join(OUT, "fig3_agent3_corridor.png"))
    g = Image.open(os.path.join(WORK, "agent_states_E2_truth.gif"))
    for k, fr in enumerate(FIG2_FRAMES, 1):
        g.seek(fr)
        g.convert("RGB").save(os.path.join(OUT, f"fig2_panel{k}.png"))


def compare(a, b):
    A = np.asarray(Image.open(a).convert("RGB"), dtype=float)
    B = np.asarray(Image.open(b).convert("RGB"), dtype=float)
    if A.shape != B.shape:
        return dict(identical=False, note=f"size {A.shape} vs {B.shape}")
    d = np.abs(A - B)
    return dict(
        identical=bool(d.max() == 0),
        mean_abs_diff=float(d.mean()),
        frac_pixels_differing=float((d.max(2) > 0).mean()),
    )


def check():
    res = {
        f: compare(os.path.join(OUT, f), os.path.join(REF, f))
        for f in ("fig4_mu.png", "fig3_agent3_corridor.png")
    }
    res["fig2"] = (
        "compare results/paper_figs/fig2_panel*.png with data/paper_figures/fig2_panel*.png visually (screen captures)"
    )
    with open(os.path.join(OUT, "check.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))
    return all(v["identical"] for k, v in res.items() if isinstance(v, dict))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if not a.check:
        run()
        collect()
    ok = check()
    print("Figs 3 and 4 identical to the paper:", ok)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
