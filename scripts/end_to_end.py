"""End-to-end runtime with injected estimates against stock Postgres on the same queries.

One row per run in results/injected/<run>/: the stock runtime of the same queries, the
injected runtime, the median per-query speedup (stock / injected), how many queries got
at least 1.5x faster or slower, and how many plans changed shape. A timeout counts as
the full timeout in totals. Shape ignores row and cost numbers. The postgres source is
Postgres's estimate of each sub-plan planned as its own query, which can differ from its
estimate inside the full query (q025: 50,073 vs 20,819 rows for c p pl), so it can change
plans too.

  python scripts/end_to_end.py results/injected/20261126-1726
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from baseline_stats import FAST_MS
from run_queries import ROOT

STOCK = ROOT / "results/vanilla/20261125-0600"
KEYS = ("Node Type", "Strategy", "Join Type", "Relation Name", "Alias", "Index Name")


def shape(plan):
    """The plan tree without numbers: node types, join types, tables and indexes."""
    p = json.loads(plan) if isinstance(plan, str) else plan
    return (tuple(p.get(k) for k in KEYS), tuple(shape(c) for c in p.get("Plans", [])))


def summary(run, stock, timeout_ms):
    df = run.merge(stock, on="qid", suffixes=("", "_s"))
    ms = df["median_ms"].where(~df["timed_out"], timeout_ms)
    ms_s = df["median_ms_s"].where(~df["timed_out_s"], timeout_ms)
    both = ~df["timed_out"] & ~df["timed_out_s"] & (pd.concat([ms, ms_s], axis=1).max(axis=1) >= FAST_MS)
    speed = (ms_s / ms)[both]
    changed = [shape(a) != shape(b) for a, b in zip(df["plan"], df["plan_s"]) if a and b]
    return {"n": len(df), "timeouts": int(df["timed_out"].sum()), "timeouts_stock": int(df["timed_out_s"].sum()),
            "stock_min": ms_s.sum() / 60e3, "injected_min": ms.sum() / 60e3,
            "speedup_p50": speed.median(), "faster": int((speed >= 1.5).sum()), "slower": int((speed <= 1 / 1.5).sum()),
            "shape_changed": sum(changed)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--timeout", type=int, default=300, help="seconds, as in the run")
    args = ap.parse_args()

    rows = []
    for f in sorted(args.run.glob("*.parquet")):
        workload = "job" if f.stem.startswith("job") else "stats_ceb"
        source = f.stem.removeprefix(workload + "_")
        stock = pd.read_parquet(STOCK / f"{workload}.parquet")
        rows.append({"workload": workload, "source": source,
                     **summary(pd.read_parquet(f), stock, args.timeout * 1e3)})
    table = pd.DataFrame(rows)
    out = ROOT / "results/end_to_end" / f"{args.run.name}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False, float_format="%.3g")
    print(table.to_string(index=False, float_format=lambda x: f"{x:.3g}"))


if __name__ == "__main__":
    main()
