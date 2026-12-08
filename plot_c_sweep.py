"""
Plot the target-network update frequency (C) sweep for Double DQN from TensorBoard event files.

Usage (from the project root, next to dqn_atari.py):
    python plot_c_sweep.py                    # Double DQN, seed 1 only (the seed every C value has)
    python plot_c_sweep.py --seeds 1 2 3      # use these seeds (C values with fewer seeds still show up)
    python plot_c_sweep.py --seeds all        # every seed found
    python plot_c_sweep.py --algo dqn         # sweep for DQN instead

Expects run dirs like:
    runs/BreakoutNoFrameskip-v4__ddqn__ddqn_C500__1__<timestamp>
i.e. <env>__<exp_name>__<tag>_C<C>__<seed>__<timestamp>, as written by dqn_atari.py.
Unfinished runs (shorter than --min-frac of the longest run) are skipped, so it is safe to run while training.

Outputs into --out-dir (default: figures/):
    c_sweep_overestimation.png   overestimation over training + mean overestimation vs C
    c_sweep_q_fixed_states.png   avg max Q on the fixed state set, one curve per C
    c_sweep_score.png            eval game score over training + late-training score vs C
    c_sweep_table.csv            per-C summary numbers
"""

import argparse
import csv
import glob
import os
import re
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from plot_results import dense_curves, load_scalars, parse_run_name, sparse_points, style_axes  # noqa: E402

ALGO_LABEL = {"dqn": "DQN", "ddqn": "Double DQN"}
C_RE = re.compile(r"_C(\d+)$")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--runs-dir", default="runs")
    p.add_argument("--out-dir", default="figures")
    p.add_argument("--algo", default="ddqn", help="exp_name to sweep (default: ddqn)")
    p.add_argument("--env", default=None, help="only use runs of this env id (default: any)")
    p.add_argument("--seeds", nargs="+", default=["1"], help="seeds to use, or 'all' (default: 1)")
    p.add_argument("--smooth", type=float, default=0.9, help="EMA weight for dense curves (0 = none)")
    p.add_argument("--grid-points", type=int, default=400)
    p.add_argument("--final-window", type=float, default=200_000, help="steps at the end used for 'final' return")
    p.add_argument(
        "--min-frac",
        type=float,
        default=0.95,
        help="skip runs whose last step is < this fraction of the longest run (unfinished runs)",
    )
    p.add_argument("--dpi", type=int, default=200)
    args = p.parse_args()
    args.seeds = None if args.seeds == ["all"] else {int(s) for s in args.seeds}
    return args


def collect_runs(args):
    """Return {C: {seed: scalars}}, keeping the newest run per (C, seed)."""
    candidates = defaultdict(list)
    for d in sorted(glob.glob(os.path.join(args.runs_dir, "*"))):
        info = parse_run_name(os.path.basename(d)) if os.path.isdir(d) else None
        if info is None or info["algo"] != args.algo or (args.env and info["env"] != args.env):
            continue
        m = C_RE.search(info["tag"])
        if not m or (args.seeds is not None and info["seed"] not in args.seeds):
            continue
        if glob.glob(os.path.join(d, "events.out.tfevents.*")):
            candidates[(int(m.group(1)), info["seed"])].append((info["ts"], d))

    runs, last_step = defaultdict(dict), {}
    for (c, seed), lst in sorted(candidates.items()):
        lst.sort()
        sc = load_scalars(lst[-1][1])
        if sc:
            runs[c][seed] = sc
            last_step[(c, seed)] = max(s[-1] for s, _ in sc.values())
    if last_step:
        longest = max(last_step.values())
        for (c, seed), ls in last_step.items():
            if ls < args.min_frac * longest:
                print(f"[skip] C={c} seed {seed}: only {int(ls):,} of {int(longest):,} steps (still running?)")
                del runs[c][seed]
    runs = {c: s for c, s in runs.items() if s}
    for c in sorted(runs):
        print(f"C={c:>6}: seeds {sorted(runs[c])}")
    return runs


def c_colors(cs):
    cmap = plt.get_cmap("viridis")
    return {c: cmap(x) for c, x in zip(sorted(cs), np.linspace(0.05, 0.85, max(len(cs), 2)))}


def mean_over_evals(sc, tag):
    """Mean of a sparse tag over all its eval points for one seed."""
    if tag not in sc or len(sc[tag][1]) == 0:
        return np.nan
    return float(np.mean(sc[tag][1]))


def last_value(sc, tag):
    if tag not in sc or len(sc[tag][1]) == 0:
        return np.nan
    return float(sc[tag][1][-1])


def final_return(sc, window):
    """Mean training episodic return over the last `window` steps (many episodes, so less noisy than 3 eval games)."""
    tag = "charts/episodic_return"
    if tag not in sc:
        return np.nan
    s, v = sc[tag]
    sel = s >= s[-1] - window
    return float(v[sel].mean()) if sel.any() else np.nan


def per_c_points(runs, fn):
    """{C: array of per-seed values}."""
    return {c: np.array([fn(sc) for sc in seeds.values()]) for c, seeds in runs.items()}


def plot_vs_c(ax, points, colors, ylabel, title):
    cs = sorted(points)
    means = [np.nanmean(points[c]) for c in cs]
    ax.plot(cs, means, color="#555555", lw=1.5, zorder=1)
    for c in cs:
        vals = points[c]
        ax.scatter([c] * len(vals), vals, color=colors[c], s=22, alpha=0.5, zorder=2, lw=0)
        ax.scatter([c], [np.nanmean(vals)], color=colors[c], s=70, edgecolor="white", lw=1.2, zorder=3)
    ax.set_xscale("log")
    ax.set_xticks(cs)
    ax.set_xticklabels([f"{c:,}" for c in cs])
    ax.minorticks_off()
    ax.set_xlabel("Target network update interval C (env steps)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def plot_sparse_by_c(ax, runs, colors, tag, ylabel, title):
    for c in sorted(runs):
        steps, ys = sparse_points(runs[c], tag)
        if steps is None:
            continue
        n = ys.shape[0]
        ax.plot(steps, ys.mean(0), color=colors[c], lw=2, marker="o", ms=5, label=f"C={c:,}" + (f" (n={n})" if n > 1 else ""))
    style_axes(ax, ylabel, title)
    ax.legend(frameon=False, fontsize=8)


def seeds_note(runs):
    ns = sorted({len(s) for s in runs.values()})
    return f"{ns[0]} seed per C" if ns == [1] else f"{'/'.join(map(str, ns))} seeds per C; small dots = individual seeds"


def save(fig, path, dpi):
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    print(f"[saved] {path}")


def main():
    args = parse_args()
    runs = collect_runs(args)
    if not runs:
        sys.exit(f"No finished '{args.algo}' runs with a _C<value> tag found in {args.runs_dir}/")
    os.makedirs(args.out_dir, exist_ok=True)
    colors = c_colors(runs)
    label = ALGO_LABEL.get(args.algo, args.algo)
    note = seeds_note(runs)

    # 1) overestimation
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.4, 4.2))
    plot_sparse_by_c(a1, runs, colors, "q_estimates/overestimation", "Q estimate - true return", f"{label}: overestimation")
    a1.axhline(0, color="#999999", lw=0.8, ls=":")
    plot_vs_c(
        a2,
        per_c_points(runs, lambda sc: mean_over_evals(sc, "q_estimates/overestimation")),
        colors,
        "Mean overestimation (all evals)",
        f"{label}: overestimation vs C",
    )
    a2.axhline(0, color="#999999", lw=0.8, ls=":")
    a2.text(0.99, 0.02, note, transform=a2.transAxes, ha="right", fontsize=7, color="#666666")
    save(fig, os.path.join(args.out_dir, "c_sweep_overestimation.png"), args.dpi)

    # 2) avg max Q on fixed states
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for c in sorted(runs):
        grid, ys = dense_curves(runs[c], "q_estimates/avg_max_q_fixed_states", args.smooth, args.grid_points)
        if grid is not None:
            ax.plot(grid, ys.mean(0), color=colors[c], lw=2, label=f"C={c:,}")
    style_axes(ax, "Avg max Q", f"{label}: avg max Q on fixed states")
    ax.legend(frameon=False, fontsize=8)
    ax.text(0.99, 0.02, f"{note}; EMA {args.smooth}", transform=ax.transAxes, ha="right", fontsize=7, color="#666666")
    save(fig, os.path.join(args.out_dir, "c_sweep_q_fixed_states.png"), args.dpi)

    # 3) score
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.4, 4.2))
    plot_sparse_by_c(a1, runs, colors, "eval/periodic_game_score", "Game score", f"{label}: periodic eval game score")
    plot_vs_c(
        a2,
        per_c_points(runs, lambda sc: final_return(sc, args.final_window)),
        colors,
        f"Game score, last {args.final_window / 1e3:g}k steps",
        f"{label}: late-training score vs C",
    )
    a2.text(0.99, 0.02, note, transform=a2.transAxes, ha="right", fontsize=7, color="#666666")
    save(fig, os.path.join(args.out_dir, "c_sweep_score.png"), args.dpi)

    # 4) table
    path = os.path.join(args.out_dir, "c_sweep_table.csv")
    metrics = {
        "mean_overestimation": lambda sc: mean_over_evals(sc, "q_estimates/overestimation"),
        "final_overestimation": lambda sc: last_value(sc, "q_estimates/overestimation"),
        "final_avg_max_q_fixed": lambda sc: last_value(sc, "q_estimates/avg_max_q_fixed_states"),
        "mean_eval_score": lambda sc: mean_over_evals(sc, "eval/periodic_game_score"),
        "final_train_return": lambda sc: final_return(sc, args.final_window),
    }
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["algorithm", "C", "seeds"] + list(metrics))
        for c in sorted(runs):
            row = [label, c, " ".join(map(str, sorted(runs[c])))]
            for fn in metrics.values():
                vals = np.array([fn(sc) for sc in runs[c].values()])
                m = np.nanmean(vals)
                row.append(f"{m:.4f}" if len(vals) == 1 else f"{m:.4f}±{np.nanstd(vals, ddof=1):.4f}")
            w.writerow(row)
    print(f"[saved] {path}")


if __name__ == "__main__":
    main()
