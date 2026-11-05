"""Plot the runtime distribution of a baseline run, one curve per benchmark.

Timed-out queries sit at the limit, so a curve ends in a jump there.

  python scripts/plot_baseline.py results/vanilla/20261103-1543
  python scripts/plot_baseline.py results/vanilla/*-1807-warm3 results/vanilla/*-1959-warm3 \
      --out results/vanilla/runtime_cdf_warm3.png
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

from baseline_stats import find_runs, limit_ms, load

CURVES = {"job": ("JOB", "#2a78d6"), "stats_ceb": ("STATS-CEB", "#eb6834")}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dirs", type=Path, nargs="+")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    runs = find_runs(args.run_dirs)
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=160, layout="constrained")
    for name, (label, color) in CURVES.items():
        if name not in runs:
            continue
        secs = np.sort(load(runs[name], name).ms.to_numpy()) / 1000
        pct = np.arange(1, len(secs) + 1) / len(secs) * 100
        ax.step(secs, pct, where="post", color=color, lw=2, label=label)

    lim = max(limit_ms(d) for d in runs.values()) / 1000
    ax.axvline(lim, color=MUTED, lw=1, ls="--")
    ax.text(lim * 0.92, 4, f"{lim:.0f} s timeout", ha="right", color=MUTED, fontsize=9)

    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
    ax.set_ylim(0, 101)
    ax.set_xlabel("Median runtime (seconds, log scale)", color=MUTED)
    ax.set_ylabel("Queries at or under this runtime (%)", color=MUTED)
    ax.set_title("Vanilla Postgres runtime distribution", loc="left", color=INK)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, length=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.legend(frameon=False, loc="upper left", labelcolor=INK)

    out = args.out or args.run_dirs[0] / "runtime_cdf.png"
    fig.savefig(out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
