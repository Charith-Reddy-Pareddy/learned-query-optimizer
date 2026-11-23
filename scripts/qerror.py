"""Q-error of predicted counts: max(est/true, true/est), both clamped to at least 1.

Reads the test predictions of train_gbdt.py and train_mscn.py (log counts) and gives the median,
90th, 99th percentile and max per split and model. Postgres's own estimates
(pg_estimates.py) on the same test sub-plans are scored as the model "postgres".

  python scripts/qerror.py stats_ceb
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from run_queries import ROOT, WORKLOADS

MODELS = ["gbdt", "mscn"]  # results/<dir> with test predictions, read if present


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

    res = ROOT / "results"
    paths = [res / d / f"{args.workload}.parquet" for d in MODELS]
    preds = pd.concat([pd.read_parquet(p) for p in paths if p.exists()], ignore_index=True)
    preds = preds.assign(est=np.exp(preds["pred"]))
    subs = pd.read_parquet(res / "subplans" / f"{args.workload}.parquet")
    pg = pd.read_parquet(res / "pg_est" / f"{args.workload}.parquet").set_index("sql")["est"]
    test = preds[preds["model"] == preds["model"].iloc[0]].drop(columns=["est", "pred"])
    test = test.merge(subs[["qid", "kind", "pos", "sql"]], on=["qid", "kind", "pos"])
    test = test.assign(model="postgres", est=test["sql"].map(pg).to_numpy(dtype=float))
    order = {s: i for i, s in enumerate(preds["split"].unique())}
    table = summary(pd.concat([preds, test], ignore_index=True))
    table = table.sort_values("split", key=lambda s: s.map(order), kind="stable")
    out = args.out or ROOT / "results/gbdt" / f"{args.workload}_qerror.csv"
    table.to_csv(out, index=False, float_format="%.3g")
    print(table.to_string(index=False, float_format=lambda x: f"{x:.3g}"))


if __name__ == "__main__":
    main()
