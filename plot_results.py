"""
Plot multi-seed DQN vs Double DQN results from TensorBoard event files.

Usage (from the project root, next to dqn_atari.py):
    python plot_results.py
    python plot_results.py --band minmax          # shade min/max instead of ±1 std
    python plot_results.py --smooth 0.95          # stronger smoothing for dense curves
    python plot_results.py --run-filter _C1000__  # match the complete C=1000 tag

Expects run dirs like:
    runs/BreakoutNoFrameskip-v4__dqn__dqn_C1000__3__<timestamp>
    runs/BreakoutNoFrameskip-v4__ddqn__ddqn_C1000__3__<timestamp>
i.e. <env>__<exp_name>__<tag>__<seed>__<timestamp>. Runs are grouped by <exp_name>.

Outputs PNGs (and overestimation tables as CSV) into --out-dir (default: figures/).
"""

import argparse
import csv
import glob
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator  # noqa: E402

# Fixed colors per algorithm (color follows the algorithm in every figure)
ALGO_STYLE = {
    "dqn": {"label": "DQN", "color": "#257de0", "marker": "o"},
    "ddqn": {"label": "Double DQN", "color": "#f47230", "marker": "s"},
}

# Dense tags: logged often -> smooth, interpolate on a common grid, then average
DENSE_TAGS = {
    "charts/episodic_return": ("Training episodic return", "Episodic return", False),
    "losses/td_loss": ("TD loss", "TD loss (log scale)", True),
    "q_estimates/td_target_mean": ("Mean TD target", "Mean TD target", False),
    "q_estimates/avg_max_q_fixed_states": ("Avg max Q on fixed states", "Avg max Q", False),
    "losses/q_values": ("Mean Q(s, a) on sampled batch", "Q value", False),
}

# Sparse tags: periodic evaluations (every 250k steps) -> average at shared steps, plot with markers
SPARSE_TAGS = {
    "q_estimates/overestimation": ("Overestimation (Q estimate - true return)", "Q estimate - true return"),
    "q_estimates/eval_avg_max_q": ("Q estimate on visited states", "Avg max Q"),
    "q_estimates/true_discounted_return": ("True discounted return", "Discounted return"),
    "eval/periodic_game_score": ("Periodic evaluation game score", "Game score"),
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--runs-dir", default="runs")
    p.add_argument("--out-dir", default="figures")
    p.add_argument("--algos", nargs="+", default=["dqn", "ddqn"], help="exp_name values to compare")
    p.add_argument("--env", default=None, help="only use runs of this env id (default: any)")
    p.add_argument("--run-filter", default=None, help="only use run dirs whose name contains this string")
    p.add_argument("--seeds", nargs="+", type=int, default=None, help="only use these seeds (default: all found)")
    p.add_argument("--smooth", type=float, default=0.9, help="EMA weight for dense tags (0 = none), like TensorBoard")
    p.add_argument("--grid-points", type=int, default=400, help="points in the common step grid for dense tags")
    p.add_argument("--band", choices=["std", "minmax"], default="std", help="shaded band: ±1 std or min/max")
    p.add_argument(
        "--min-frac",
        type=float,
        default=0.9,
        help="skip runs whose last step is < this fraction of the longest run (filters out short test runs)",
    )
    p.add_argument("--dpi", type=int, default=200)
    return p.parse_args()


# ----------------------------------------------------------------------------- loading
def parse_run_name(name):
    parts = name.split("__")
    if len(parts) < 5:
        return None
    try:
        seed = int(parts[-2])
        ts = int(parts[-1])
    except ValueError:
        return None
    return {"env": parts[0], "algo": parts[1], "tag": "__".join(parts[2:-2]), "seed": seed, "ts": ts}


def load_scalars(run_dir):
    ea = EventAccumulator(run_dir, size_guidance={"scalars": 0})
    ea.Reload()
    out = {}
    for tag in ea.Tags().get("scalars", []):
        ev = ea.Scalars(tag)
        steps = np.array([e.step for e in ev], dtype=np.float64)
        vals = np.array([e.value for e in ev], dtype=np.float64)
        order = np.argsort(steps, kind="stable")
        out[tag] = (steps[order], vals[order])
    return out


def collect_runs(args):
    """Return {algo: {seed: scalars}}, keeping the newest run per (algo, seed)."""
    candidates = defaultdict(list)
    for d in sorted(glob.glob(os.path.join(args.runs_dir, "*"))):
        if not os.path.isdir(d):
            continue
        name = os.path.basename(d)
        info = parse_run_name(name)
        if info is None or info["algo"] not in args.algos:
            continue
        if args.env and info["env"] != args.env:
            continue
        if args.run_filter and args.run_filter not in name:
            continue
        if args.seeds and info["seed"] not in args.seeds:
            continue
        if not glob.glob(os.path.join(d, "events.out.tfevents.*")):
            continue
        candidates[(info["algo"], info["seed"])].append((info["ts"], d))

    runs = defaultdict(dict)
    last_step = {}
    for (algo, seed), lst in sorted(candidates.items()):
        lst.sort()
        if len(lst) > 1:
            print(f"[warn] {len(lst)} runs for {algo} seed {seed}; using newest: {os.path.basename(lst[-1][1])}")
        d = lst[-1][1]
        sc = load_scalars(d)
        if not sc:
            print(f"[skip] {os.path.basename(d)}: no scalars")
            continue
        runs[algo][seed] = sc
        last_step[(algo, seed)] = max(s[-1] for s, _ in sc.values())

    # drop short/unfinished runs (e.g. quick tests)
    if last_step:
        longest = max(last_step.values())
        for (algo, seed), ls in last_step.items():
            if ls < args.min_frac * longest:
                print(f"[skip] {algo} seed {seed}: only {int(ls)} steps (< {args.min_frac:.0%} of {int(longest)})")
                del runs[algo][seed]

    for algo in args.algos:
        print(f"{ALGO_STYLE.get(algo, {'label': algo})['label']:>12}: seeds {sorted(runs.get(algo, {}).keys())}")
    return runs


# ----------------------------------------------------------------------------- processing
def ema(values, weight):
    """TensorBoard-style debiased exponential moving average."""
    if weight <= 0 or len(values) == 0:
        return values
    out = np.empty_like(values)
    last, num = 0.0, 0
    for i, v in enumerate(values):
        last = last * weight + (1 - weight) * v
        num += 1
        out[i] = last / (1 - weight**num)
    return out


def dense_curves(seed_runs, tag, smooth, n_points):
    """Smooth each seed, interpolate onto a shared grid. Returns grid, array [n_seeds, n_points]."""
    series = [sc[tag] for sc in seed_runs.values() if tag in sc and len(sc[tag][0]) > 1]
    if not series:
        return None, None
    lo = max(s[0] for s, _ in series)
    hi = min(s[-1] for s, _ in series)
    grid = np.linspace(lo, hi, n_points)
    ys = np.stack([np.interp(grid, s, ema(v, smooth)) for s, v in series])
    return grid, ys


def sparse_points(seed_runs, tag):
    """Values at eval steps shared by all seeds. Returns steps, array [n_seeds, n_steps]."""
    series = [sc[tag] for sc in seed_runs.values() if tag in sc and len(sc[tag][0]) > 0]
    if not series:
        return None, None
    common = sorted(set.intersection(*[set(s.tolist()) for s, _ in series]))
    if not common:
        return None, None
    common = np.array(common)
    ys = np.stack([v[np.searchsorted(s, common)] for s, v in series])
    return common, ys


def band(ys, kind):
    mean = ys.mean(axis=0)
    if kind == "std":
        sd = ys.std(axis=0, ddof=1) if ys.shape[0] > 1 else np.zeros_like(mean)
        return mean, mean - sd, mean + sd
    return mean, ys.min(axis=0), ys.max(axis=0)


# ----------------------------------------------------------------------------- plotting
def style_axes(ax, ylabel, title):
    ax.set_xlabel("Environment steps")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x / 1e6:g}M" if x else "0"))


def band_label(kind, n):
    return f"mean ± 1 std over {n} seeds" if kind == "std" else f"mean, min–max over {n} seeds"


def plot_dense(runs, args, tag, title, ylabel, logy, path):
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    n_used = 0
    for algo in args.algos:
        if algo not in runs or not runs[algo]:
            continue
        grid, ys = dense_curves(runs[algo], tag, args.smooth, args.grid_points)
        if grid is None:
            continue
        st = ALGO_STYLE.get(algo, {"label": algo, "color": None})
        m, lo, hi = band(ys, args.band)
        if logy:
            lo = np.maximum(lo, 1e-8)
        ax.plot(grid, m, color=st["color"], lw=2, label=f"{st['label']} (n={ys.shape[0]})")
        ax.fill_between(grid, lo, hi, color=st["color"], alpha=0.2, lw=0)
        n_used = max(n_used, ys.shape[0])
    if not n_used:
        plt.close(fig)
        print(f"[skip] {tag}: not found")
        return
    if logy:
        ax.set_yscale("log")
    style_axes(ax, ylabel, title)
    ax.text(0.99, 0.01, f"{band_label(args.band, n_used)}; EMA smoothing {args.smooth}",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=7, color="#666666")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=args.dpi)
    plt.close(fig)
    print(f"saved {path}")


def plot_sparse(runs, args, tag, title, ylabel, path, zero_line=False):
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    n_used = 0
    for algo in args.algos:
        if algo not in runs or not runs[algo]:
            continue
        steps, ys = sparse_points(runs[algo], tag)
        if steps is None:
            continue
        st = ALGO_STYLE.get(algo, {"label": algo, "color": None, "marker": "o"})
        m, lo, hi = band(ys, args.band)
        ax.plot(steps, m, color=st["color"], lw=2, marker=st["marker"], ms=7,
                mec="white", mew=1.5, label=f"{st['label']} (n={ys.shape[0]})")
        ax.fill_between(steps, lo, hi, color=st["color"], alpha=0.2, lw=0)
        n_used = max(n_used, ys.shape[0])
    if not n_used:
        plt.close(fig)
        print(f"[skip] {tag}: not found")
        return
    if zero_line:
        ax.axhline(0, color="#999999", lw=1, ls=":")
    style_axes(ax, ylabel, title)
    ax.text(0.99, 0.01, band_label(args.band, n_used), transform=ax.transAxes,
            ha="right", va="bottom", fontsize=7, color="#666666")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=args.dpi)
    plt.close(fig)
    print(f"saved {path}")


def plot_q_vs_true(runs, args, path):
    """One panel per algorithm: Q estimate (solid) vs true discounted return (dashed), shared y-axis."""
    algos = [a for a in args.algos if runs.get(a)]
    if not algos:
        return
    fig, axes = plt.subplots(1, len(algos), figsize=(5.2 * len(algos), 4.2), sharey=True, squeeze=False)
    for ax, algo in zip(axes[0], algos):
        st = ALGO_STYLE.get(algo, {"label": algo, "color": None, "marker": "o"})
        n = 0
        for tag, ls, name in (
            ("q_estimates/eval_avg_max_q", "-", "Q estimate (avg max Q)"),
            ("q_estimates/true_discounted_return", "--", "True discounted return"),
        ):
            steps, ys = sparse_points(runs[algo], tag)
            if steps is None:
                continue
            m, lo, hi = band(ys, args.band)
            ax.plot(steps, m, color=st["color"], lw=2, ls=ls, marker=st["marker"], ms=7,
                    mfc=st["color"] if ls == "-" else "white", mec=st["color"], mew=1.5, label=name)
            ax.fill_between(steps, lo, hi, color=st["color"], alpha=0.15 if ls == "-" else 0.08, lw=0)
            n = max(n, ys.shape[0])
        style_axes(ax, "Value", f"{st['label']}: Q estimate vs true return")
        ax.text(0.99, 0.01, band_label(args.band, n), transform=ax.transAxes,
                ha="right", va="bottom", fontsize=7, color="#666666")
        ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=args.dpi)
    plt.close(fig)
    print(f"saved {path}")


# ----------------------------------------------------------------------------- table
def overestimation_table(runs, args, path):
    tag = "q_estimates/overestimation"
    rows = []
    print("\nMean overestimation (Q estimate - true discounted return) over all eval points")
    print(f"{'Algorithm':<12} {'Seed':>6} {'#evals':>7} {'Mean':>9} {'Final':>9}")
    print("-" * 47)
    for algo in args.algos:
        label = ALGO_STYLE.get(algo, {"label": algo})["label"]
        means, finals = [], []
        for seed, sc in sorted(runs.get(algo, {}).items()):
            if tag not in sc:
                continue
            _, v = sc[tag]
            means.append(v.mean())
            finals.append(v[-1])
            rows.append([label, seed, len(v), f"{v.mean():.4f}", f"{v[-1]:.4f}"])
            print(f"{label:<12} {seed:>6} {len(v):>7} {v.mean():>9.3f} {v[-1]:>9.3f}")
        if means:
            mm, fm = np.mean(means), np.mean(finals)
            ms = np.std(means, ddof=1) if len(means) > 1 else 0.0
            fs = np.std(finals, ddof=1) if len(finals) > 1 else 0.0
            rows.append([label, "mean±std", "", f"{mm:.4f}±{ms:.4f}", f"{fm:.4f}±{fs:.4f}"])
            print(f"{label:<12} {'all':>6} {'':>7} {mm:>9.3f} {fm:>9.3f}   (std across seeds: {ms:.3f} / {fs:.3f})")
        print("-" * 47)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["algorithm", "seed", "num_evals", "mean_overestimation", "final_overestimation"])
        w.writerows(rows)
    print(f"saved {path}")


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    runs = collect_runs(args)
    if not any(runs.values()):
        raise SystemExit(f"No matching runs found in {args.runs_dir}/")

    for tag, (title, ylabel, logy) in DENSE_TAGS.items():
        plot_dense(runs, args, tag, title, ylabel, logy,
                   os.path.join(args.out_dir, tag.replace("/", "_") + ".png"))
    for tag, (title, ylabel) in SPARSE_TAGS.items():
        plot_sparse(runs, args, tag, title, ylabel,
                    os.path.join(args.out_dir, tag.replace("/", "_") + ".png"),
                    zero_line=(tag == "q_estimates/overestimation"))
    plot_q_vs_true(runs, args, os.path.join(args.out_dir, "q_estimate_vs_true_return.png"))
    overestimation_table(runs, args, os.path.join(args.out_dir, "overestimation_table.csv"))


if __name__ == "__main__":
    main()
