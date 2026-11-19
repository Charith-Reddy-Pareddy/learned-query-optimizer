"""Assign each query to train, val or test.

Splits are by query, not by sub-plan: the sub-plans of one query share tables and
filters, so putting them on both sides would leak. One column per kind of split.

  random  a seeded shuffle of the queries, 70/10/20

  python scripts/splits.py job
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from run_queries import ROOT, WORKLOADS

FRACS = {"train": 0.7, "val": 0.1, "test": 0.2}


def random_split(qids, seed):
    order = np.random.default_rng(seed).permutation(len(qids))
    n_train = round(FRACS["train"] * len(qids))
    n_val = round(FRACS["val"] * len(qids))
    side = np.array(["test"] * len(qids), dtype=object)
    side[order[:n_train]] = "train"
    side[order[n_train:n_train + n_val]] = "val"
    return side


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("workload", choices=WORKLOADS)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    qids = sorted(q for q, _, _ in WORKLOADS[args.workload][1]())
    df = pd.DataFrame({"qid": qids})
    df["random"] = random_split(qids, args.seed)

    out = args.out or ROOT / "results/splits" / f"{args.workload}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    print(f"{out}: {len(df)} queries,", df["random"].value_counts().to_dict())


if __name__ == "__main__":
    main()
