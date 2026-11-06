"""Compare two runs of the same queries, usually taken in different sessions.

Ratio is b/a on median runtime. Fold is the same shift with direction dropped, so
1.5 means 1.5x either way. Queries that timed out in either run are left out.

  python scripts/compare_runs.py results/a/job.parquet results/b/job.parquet
"""
import argparse

import pandas as pd

from baseline_stats import FAST_MS


def compare(a, b):
    df = a.merge(b, on="qid", suffixes=("_a", "_b"))
    plans_same = int((df.plan_a == df.plan_b).sum())
    df = df[~df.timed_out_a & ~df.timed_out_b]
    df = df[df[["median_ms_a", "median_ms_b"]].max(axis=1) >= FAST_MS].copy()
    df["ratio"] = df.median_ms_b / df.median_ms_a
    df["fold"] = df.ratio.where(df.ratio >= 1, 1 / df.ratio)
    return df, plans_same


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--over", type=float, default=1.5, help="fold to count queries above")
    args = ap.parse_args()

    df, plans_same = compare(pd.read_parquet(args.a), pd.read_parquet(args.b))
    print(f"{len(df)} queries >= {FAST_MS}ms, {plans_same} with the same plan in both")
    print(f"ratio b/a  p50 {df.ratio.median():.2f}  min {df.ratio.min():.2f}  max {df.ratio.max():.2f}")
    print(f"fold       p50 {df.fold.median():.2f}  p95 {df.fold.quantile(0.95):.2f}  max {df.fold.max():.2f}")
    print(f"over {args.over}x: {int((df.ratio > args.over).sum())} slower, "
          f"{int((df.ratio < 1 / args.over).sum())} faster")
    print(df.nlargest(5, "fold")[["qid", "median_ms_a", "median_ms_b", "ratio"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
