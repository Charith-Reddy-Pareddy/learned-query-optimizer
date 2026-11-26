"""Q-error by sub-plan size on the by_joins split, where test queries join more tables.

Size is the number of tables in a sub-plan. Sizes above the largest one in the training
queries were never seen in training, so their rows show how each model extrapolates.
One row per size: n, median Q-error per model (and Postgres), and whether it was seen.

  python scripts/drift.py job
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from qerror import MODELS, qerror
from run_queries import ROOT, WORKLOADS

SPLIT = "by_joins"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("workload", choices=WORKLOADS)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    res = ROOT / "results"
    subs = pd.read_parquet(res / "subplans" / f"{args.workload}.parquet")
    subs = subs.assign(size=subs["rels"].str.split().str.len())
    split = pd.read_parquet(res / "splits" / f"{args.workload}.parquet").set_index("qid")[SPLIT]
    seen = subs.loc[subs["qid"].map(split) == "train", "size"].max()

    preds = pd.concat([pd.read_parquet(res / d / f"{args.workload}.parquet") for d in MODELS])
    preds = preds[preds["split"] == SPLIT].assign(est=lambda d: np.exp(d["pred"]))
    pg = pd.read_parquet(res / "pg_est" / f"{args.workload}.parquet").set_index("sql")["est"]
    one = preds[preds["model"] == preds["model"].iloc[0]].merge(subs, on=["qid", "kind", "pos"])
    preds = pd.concat([preds.merge(subs[["qid", "kind", "pos", "size"]], on=["qid", "kind", "pos"]),
                       one.assign(model="postgres", est=one["sql"].map(pg).to_numpy(dtype=float))])
    preds["q"] = qerror(preds["est"].to_numpy(dtype=float), preds["count"].to_numpy(dtype=float))

    table = preds.pivot_table(index="size", columns="model", values="q", aggfunc="median")
    table.insert(0, "n", one.groupby("size").size())
    table.insert(1, "seen", table.index <= seen)
    out = args.out or res / "drift" / f"{args.workload}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, float_format="%.3g")
    print(f"largest training size {seen}")
    print(table.to_string(float_format=lambda x: f"{x:.3g}"))


if __name__ == "__main__":
    main()
