"""Monte Carlo analysis: Table II (social valuation), Delta-u study (P1 vs P4), safety, plots.

    # numbers in the paper, from the archived raw outputs
    python scripts/analyze_mc.py --source archive

    # your own re-run (scripts/run_mc.py)
    python scripts/analyze_mc.py --source results/mc

Definitions (paper Sec. IV-C):
  V_soc        = - sum_i J_i(X_i, U_i, theta_i)  (realized agent trajectories, TRUE weights)
                 -> column "*_agent_vals.agent{i}" summed over agents
  Delta u      = u_liar^truth - u_liar^misreport, evaluated for the misreporting agent only
                 P4: u = -J - t (with VCG transfer)      -> "*_agent_utils"
                 P1: u = -J     (same runs, no transfer)  -> "*_agent_vals"
Run selection:
  Table II     : trials present (successful) in ALL of P2, P3, P4
  Delta u      : all successful P4 trials
"""

import argparse
import glob
import json
import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VARIANTS = ["P2", "P3", "P4"]
PAPER = {  # values printed in the paper (Table II, Sec. IV-C3)
    "table2": {
        "P2": (-3.30854, -3.3431),
        "P3": (-3.30907, -3.34105),
        "P4": (-3.30782, -3.33867),
    },
    "du_P1": -2.4e5,
    "du_P4": 2.74e6,
}


def load_variant(source, var):
    if source == "archive":
        d = os.path.join(ROOT, "data", "archive_apr2026", var, "runs")
    else:
        d = os.path.join(source, var)
    runs = {}
    for p in sorted(glob.glob(os.path.join(d, "run_*_summary.json"))):
        with open(p) as f:
            s = json.load(f)
        if s.get("status", "success") != "success":
            continue
        runs[int(s["run_id"])] = s
    return runs


def soc_val(s, pre):
    return sum(float(v) for v in s[f"{pre}_agent_vals"].values())


def delta_u(s, kind):
    a = f"agent{int(s['lieid'])}"
    return float(s[f"truth_agent_{kind}"][a]) - float(s[f"lie_agent_{kind}"][a])


def stats(x):
    x = np.asarray(x, float)
    return {
        "n": int(x.size),
        "mean": float(x.mean()),
        "std": float(x.std(ddof=1)) if x.size > 1 else float("nan"),
        "median": float(np.median(x)),
        "min": float(x.min()),
        "max": float(x.max()),
        "frac_neg": float(np.mean(x < 0)),
    }


def bar(ax, labels, means, stds, ylabel, title, highlight="P4"):
    cols = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
    xs = np.arange(len(labels))
    ax.bar(
        xs,
        means,
        yerr=stds,
        capsize=4,
        color=[cols[i % 4] for i in range(len(labels))],
        alpha=0.85,
    )
    ax.set_xticks(xs, [l + (" (ours)" if l == highlight else "") for l in labels])
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, axis="y", alpha=0.4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--source",
        default="archive",
        help="'archive' or a results dir containing P2/P3/P4",
    )
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    tag = (
        "archive"
        if a.source == "archive"
        else os.path.basename(os.path.normpath(a.source))
    )
    out = a.out or os.path.join(ROOT, "results", "analysis", tag)
    os.makedirs(out, exist_ok=True)

    data = {v: load_variant(a.source, v) for v in VARIANTS}
    lines = [f"# Monte Carlo analysis  (source = {a.source})", ""]
    lines += ["| variant | successful trials |", "|---|---:|"]
    lines += [f"| {v} | {len(data[v])} |" for v in VARIANTS]
    lines.append("")

    # ---------------- Table II ----------------
    have_all = all(data[v] for v in VARIANTS)
    table2 = {}
    if have_all:
        common = sorted(set.intersection(*[set(data[v]) for v in VARIANTS]))
        lines += [
            f"## Table II: average social valuation (x1e8) over the {len(common)} trials common to P2, P3, P4",
            "",
            "| reporting | P2 | P3 | P4 (ours) |",
            "|---|---:|---:|---:|",
        ]
        for pre, name in (("truth", "Truthful"), ("lie", "Misreport")):
            vals = {
                v: np.mean([soc_val(data[v][i], pre) for i in common]) / 1e8
                for v in VARIANTS
            }
            sds = {
                v: np.std([soc_val(data[v][i], pre) for i in common], ddof=1) / 1e8
                for v in VARIANTS
            }
            table2[pre] = (vals, sds)
            best = max(vals, key=vals.get)
            lines.append(
                f"| {name} | "
                + " | ".join(
                    (f"**{vals[v]:.5f}**" if v == best else f"{vals[v]:.5f}")
                    for v in VARIANTS
                )
                + " |"
            )
        lines += [
            "",
            "Paper: Truthful -3.30854 / -3.30907 / **-3.30782**; Misreport -3.3431 / -3.34105 / **-3.33867**",
            "",
        ]
        with open(os.path.join(out, "table2.csv"), "w") as f:
            f.write("reporting,variant,mean_x1e8,std_x1e8,n\n")
            for pre in table2:
                for v in VARIANTS:
                    f.write(
                        f"{pre},{v},{table2[pre][0][v]:.6f},{table2[pre][1][v]:.6f},{len(common)}\n"
                    )
        with open(os.path.join(out, "table2_common_run_ids.txt"), "w") as f:
            f.write(" ".join(map(str, common)) + "\n")

    # ---------------- Delta u: P1 vs P4 ----------------
    du = {}
    if data["P4"]:
        p4 = list(data["P4"].values())
        du["P1"] = stats([delta_u(s, "vals") for s in p4])
        du["P4"] = stats([delta_u(s, "utils") for s in p4])
        lines += [
            f"## Delta u = u_truth - u_misreport of the misreporting agent ({len(p4)} successful P4 trials)",
            "",
            "| | mean | median | std | min | max | fraction < 0 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for k in ("P1", "P4"):
            d = du[k]
            lines.append(
                f"| {k} | {d['mean']:.4g} | {d['median']:.4g} | {d['std']:.4g} | {d['min']:.4g} | {d['max']:.4g} | {d['frac_neg']:.2f} |"
            )
        lines += ["", "Paper: mean Delta u(P1) = -2.4e5, mean Delta u(P4) = 2.74e6", ""]
        with open(os.path.join(out, "delta_u.json"), "w") as f:
            json.dump(du, f, indent=2)

    # ---------------- safety ----------------
    lines += [
        "## Safety: minimum pairwise distance of the executed (agent-level) trajectories (2r = 0.6 m)",
        "",
        "| variant | case | min over trials | trials with d_min < 0.6 - 1e-3 |",
        "|---|---|---:|---:|",
    ]
    for v in VARIANTS:
        if not data[v]:
            continue
        for pre in ("truth", "lie"):
            d = [float(s[f"{pre}_agent_min_pairwise_dist"]) for s in data[v].values()]
            lines.append(
                f"| {v} | {pre} | {min(d):.4f} | {sum(x < 0.6 - 1e-3 for x in d)} |"
            )
    lines.append("")

    # ---------------- runtimes ----------------
    lines += [
        "## Runtime per closed-loop solve (truthful case), seconds",
        "",
        "| variant | central mean | agent mean |",
        "|---|---:|---:|",
    ]
    for v in VARIANTS:
        if data[v]:
            c = [float(s["truth_central_runtime_s"]) for s in data[v].values()]
            g = [float(s["truth_agent_runtime_s"]) for s in data[v].values()]
            lines.append(f"| {v} | {np.mean(c):.1f} | {np.mean(g):.2f} |")
    lines.append("")

    # ---------------- figures ----------------
    plt.rcParams.update(
        {"font.family": "serif", "mathtext.fontset": "cm", "font.size": 9}
    )
    if table2:
        fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8))
        for ax, pre, title in (
            (axs[0], "truth", "Truthful"),
            (axs[1], "lie", "Misreport"),
        ):
            m, s = table2[pre]
            bar(
                ax,
                VARIANTS,
                [m[v] for v in VARIANTS],
                [s[v] for v in VARIANTS],
                r"$V_{soc}$ ($\times 10^8$)",
                f"{title}: social valuation",
            )
            lo = min(m[v] - s[v] for v in VARIANTS)
            hi = max(m[v] + s[v] for v in VARIANTS)
            ax.set_ylim(lo - 0.1 * abs(hi - lo), min(0, hi + 0.1 * abs(hi - lo)))
        fig.tight_layout()
        fig.savefig(os.path.join(out, "table2_social_valuation.png"), dpi=300)
        plt.close(fig)
    if du:
        fig, ax = plt.subplots(figsize=(3.6, 2.8))
        bar(
            ax,
            ["P1", "P4"],
            [du["P1"]["mean"], du["P4"]["mean"]],
            [0, 0],
            r"mean $\Delta u$",
            r"$\Delta u = u^{truth} - u^{misreport}$",
        )
        ax.axhline(0, color="k", lw=0.8)
        fig.tight_layout()
        fig.savefig(os.path.join(out, "delta_u.png"), dpi=300)
        plt.close(fig)

    with open(os.path.join(out, "report.md"), "w") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))
    print(f"[saved] {out}")


if __name__ == "__main__":
    main()
