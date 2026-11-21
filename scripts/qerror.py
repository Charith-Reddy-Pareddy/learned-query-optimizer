"""Q-error of predicted counts: max(est/true, true/est), both clamped to at least 1.

Reads the test predictions of train_gbdt.py (log counts) and gives the median,
90th, 99th percentile and max per split and model.

  python scripts/qerror.py stats_ceb
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from run_queries import ROOT, WORKLOADS


def qerror(est, true):
    est, true = np.maximum(est, 1.0), np.maximum(true, 1.0)
    return np.maximum(est / true, true / est)


def summary(df):
    """One row per split and model; df has split, model, est, count."""
    df = df.assign(q=qerror(df["est"].to_numpy(), df["count"].to_numpy(dtype=float)))
    g = df.groupby(["split", "model"], sort=False)["q"]
    return pd.DataFrame({"n": g.size(), "median": g.median(), "p90": g.quantile(0.9),
                         "p99": g.quantile(0.99), "max": g.max()}).reset_index()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("workload", choices=WORKLOADS)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    preds = pd.read_parquet(ROOT / "results/gbdt" / f"{args.workload}.parquet")
    table = summary(preds.assign(est=np.exp(preds["pred"])))
    out = args.out or ROOT / "results/gbdt" / f"{args.workload}_qerror.csv"
    table.to_csv(out, index=False, float_format="%.3g")
    print(table.to_string(index=False, float_format=lambda x: f"{x:.3g}"))


if __name__ == "__main__":
    main()
