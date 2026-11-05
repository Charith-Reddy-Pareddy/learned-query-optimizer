"""Summarize a baseline run: latencies with timeouts held at the limit, plus run noise.

Noise is max/min over a query's timed runs. A later speedup or regression smaller
than this is not distinguishable from repeat-run variation.

  python scripts/baseline_stats.py results/vanilla/20261103-1543
  python scripts/baseline_stats.py results/vanilla/*-1807-warm3 results/vanilla/*-1959-warm3
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

FAST_MS = 100  # noise stats skip queries shorter than this


def limit_ms(run_dir):
    return int(re.search(r"timeout (\d+)s", (run_dir / "meta.txt").read_text())[1]) * 1000


def find_runs(run_dirs):
    """Map workload name to the folder holding it; a later folder wins."""
    return {n: d for d in run_dirs for n in ("job", "stats_ceb")
            if (d / f"{n}.parquet").exists()}


def load(run_dir, name):
    df = pd.read_parquet(run_dir / f"{name}.parquet")
    df["ms"] = df.median_ms.fillna(limit_ms(run_dir))
    done = ~df.timed_out
    df.loc[done, "spread"] = df.loc[done, "runs_ms"].map(lambda r: max(r) / min(r))
    return df


def summarize(df):
    done = df[~df.timed_out]
    slow = done[done.ms >= FAST_MS]
    runs = np.stack(done.runs_ms.to_numpy())
    return {
        "queries": len(df),
        "timeouts": int(df.timed_out.sum()),
        "total_min (at least)": df.ms.sum() / 60000,
        "p50_ms": df.ms.median(),
        "p95_ms": df.ms.quantile(0.95),
        "p99_ms": df.ms.quantile(0.99),
        f"queries >= {FAST_MS}ms": len(slow),
        "spread_p50": slow.spread.median(),
        "spread_p95": slow.spread.quantile(0.95),
        "spread_max": slow.spread.max(),
        "run1/run3 p50": np.median(runs[:, 0] / runs[:, 2]),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dirs", type=Path, nargs="+")
    args = ap.parse_args()

    dfs = {n: load(d, n) for n, d in find_runs(args.run_dirs).items()}
    print(pd.DataFrame({n: summarize(d) for n, d in dfs.items()}).round(2).to_string())
    for n, d in dfs.items():
        print(f"\n{n}: noisiest")
        top = d[d.ms >= FAST_MS].nlargest(5, "spread")
        print(top[["qid", "ms", "spread"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
