"""Flatten the MSCN sets of each sub-plan into one fixed-width row for boosted trees.

Per table: how many aliases of it the sub-plan reads (0 if none) and the fraction of
its sample rows that pass the filters (the smallest over its aliases, NaN if absent).
Per join edge: 0/1. Per predicate column: the scaled range [lo, hi] the filters
leave (= sets both, NaN if the column is not filtered; != is only in the bitmaps).
The target is log(count), counts below 1 taken as 1.

Sub-plans whose COUNT timed out have no target and are dropped.

  python scripts/gbdt_data.py stats_ceb
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import psycopg

from run_queries import ROOT, WORKLOADS

SPLITS = ["random", "by_template", "by_joins"]


def sample_sizes(db, tables, port=5433):
    pw = os.environ.get("PGPASSWORD", "postgres")
    dsn = f"host=127.0.0.1 port={port} dbname={db} user=postgres password={pw}"
    with psycopg.connect(dsn) as conn:
        return {t: conn.execute(f"SELECT count(*) FROM sample.{t}").fetchone()[0]
                for t in tables}


def flatten(feats, vocab, sizes):
    tabs, joins, cols = vocab["tables"], vocab["joins"], vocab["pred_cols"]
    n = len(feats)
    count = np.zeros((n, len(tabs)))
    frac = np.full((n, len(tabs)), np.nan)
    edge = np.zeros((n, len(joins)))
    lo = np.full((n, len(cols)), np.nan)
    hi = np.full((n, len(cols)), np.nan)
    for i, r in enumerate(feats.itertuples()):
        for t, b in zip(r.tables, r.bitmaps):
            f = np.unpackbits(np.frombuffer(b, np.uint8)).sum() / sizes[tabs[t]]
            count[i, t] += 1
            frac[i, t] = np.fmin(frac[i, t], f)
        edge[i, r.joins] = 1
        for c, op, v in zip(r.pred_cols, r.pred_ops, r.pred_vals):
            op = vocab["ops"][op]
            if op in ("=", ">", ">="):
                lo[i, c] = np.fmax(lo[i, c], v)
            if op in ("=", "<", "<="):
                hi[i, c] = np.fmin(hi[i, c], v)
            if op != "!=":  # a one-sided filter leaves the other end open
                lo[i, c] = np.fmax(lo[i, c], 0.0)
                hi[i, c] = np.fmin(hi[i, c], 1.0)
    parts = [(count, [f"n:{t}" for t in tabs]), (frac, [f"frac:{t}" for t in tabs]),
             (edge, [f"join:{j}" for j in joins]),
             (lo, [f"lo:{c}" for c in cols]), (hi, [f"hi:{c}" for c in cols])]
    return pd.DataFrame(np.hstack([p for p, _ in parts]),
                        columns=[c for _, names in parts for c in names])


def labeled(workload):
    """(feats, vocab, rows, y, dropped) for the sub-plans that have a count.

    rows has qid, kind, pos, count and one column per split; y = log(count)."""
    res = ROOT / "results"
    feats = pd.read_parquet(res / "features" / f"{workload}.parquet")
    vocab = json.loads((res / "features" / f"{workload}.vocab.json").read_text())
    subs = pd.read_parquet(res / "subplans" / f"{workload}.parquet")
    counts = pd.read_parquet(res / "true_counts" / f"{workload}.parquet")
    splits = pd.read_parquet(res / "splits" / f"{workload}.parquet")

    rows = feats[["qid", "kind", "pos"]].copy()
    rows["count"] = subs["sql"].map(counts.set_index("sql")["count"]).to_numpy()
    rows = rows.merge(splits[["qid"] + SPLITS], on="qid", how="left")
    keep = rows["count"].notna().to_numpy()
    rows = rows[keep].reset_index(drop=True)
    y = np.log(np.maximum(rows["count"].to_numpy(dtype=float), 1.0))
    return feats[keep].reset_index(drop=True), vocab, rows, y, int((~keep).sum())


def load(workload, port=5433):
    """(rows, X, y, dropped) with X the flattened features."""
    feats, vocab, rows, y, dropped = labeled(workload)
    sizes = sample_sizes(WORKLOADS[workload][0], vocab["tables"], port)
    return rows, flatten(feats, vocab, sizes), y, dropped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("workload", choices=WORKLOADS)
    ap.add_argument("--port", type=int, default=5433)
    args = ap.parse_args()
    rows, X, y, dropped = load(args.workload, args.port)
    print(f"{args.workload}: {len(rows)} sub-plans, {X.shape[1]} features, "
          f"{dropped} dropped without a count")
    for s in SPLITS:
        print(f"  {s}:", rows[s].value_counts().to_dict())


if __name__ == "__main__":
    main()
