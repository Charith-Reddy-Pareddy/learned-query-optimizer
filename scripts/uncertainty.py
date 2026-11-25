"""How well the two uncertainty estimates work, per split.

quantile  LightGBM low/high quantiles (train_quantile.py): the interval [q10, q90]
          and its width; the point estimate is q50.
ensemble  MSCN runs with different seeds (train_mscn.py --seed): the mean and std
          of their log predictions; the interval is mean +/- 1.28 std, which is
          80% for a normal spread. The point estimate is the mean.

For each: coverage (share of true log counts inside the interval, 0.8 is the
target), mean width in log space, median Q-error of the point estimate, and the
rank correlation (Spearman) between the width and the Q-error, which says
whether the model is less sure exactly where it is more wrong.

  python scripts/uncertainty.py stats_ceb
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from qerror import qerror
from run_queries import ROOT, WORKLOADS

KEY = ["qid", "kind", "pos", "split"]


def spearman(a, b):
    return np.corrcoef(pd.Series(a).rank(), pd.Series(b).rank())[0, 1]


def score(df, name, lo, hi, point):
    """One row per split; df has split, count and the given log-count columns."""
    out = []
    for split, g in df.groupby("split", sort=False):
        y = np.log(np.maximum(g["count"].to_numpy(dtype=float), 1.0))
        width = (g[hi] - g[lo]).to_numpy()
        q = qerror(np.exp(g[point].to_numpy()), g["count"].to_numpy(dtype=float))
        out.append({"split": split, "method": name, "n": len(g),
                    "coverage": np.mean((g[lo] <= y) & (y <= g[hi])),
                    "width": width.mean(), "median_q": np.median(q),
                    "spearman": spearman(width, q)})
    return out


def ensemble(res, workload, seeds, suffix=""):
    """Mean and std of the seeds' log predictions; suffix "_val" reads the val rows."""
    runs = [pd.read_parquet(res / "mscn" / (f"{workload}{suffix}.parquet" if s == 7
                                            else f"{workload}_s{s}{suffix}.parquet")) for s in seeds]
    base = runs[0][KEY + ["count"]]
    preds = np.stack([base[KEY].merge(r, on=KEY, how="left")["pred"].to_numpy() for r in runs])
    mean, std = preds.mean(0), preds.std(0)
    return base.assign(mean=mean, lo=mean - 1.28 * std, hi=mean + 1.28 * std)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("workload", choices=WORKLOADS)
    ap.add_argument("--seeds", type=int, nargs="+", default=[7, 8, 9, 10, 11])
    ap.add_argument("--quantile", type=Path)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    res = ROOT / "results"
    quant = pd.read_parquet(args.quantile or res / "quantile" / f"{args.workload}.parquet")
    rows = score(quant, "quantile", "q10", "q90", "q50")
    rows += score(ensemble(res, args.workload, args.seeds), "ensemble", "lo", "hi", "mean")
    table = pd.DataFrame(rows)
    out = args.out or res / "uncertainty" / f"{args.workload}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False, float_format="%.3g")
    print(table.to_string(index=False, float_format=lambda x: f"{x:.3g}"))


if __name__ == "__main__":
    main()
