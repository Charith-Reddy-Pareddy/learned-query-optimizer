"""Assign each query to train, val or test.

Splits are by query, not by sub-plan: the sub-plans of one query share tables and
filters, so putting them on both sides would leak. One column per kind of split.

  random    a seeded shuffle of the queries, 70/10/20
  by_template  whole templates go to one side, so test queries have join graphs
               never seen in training. A template (column template) is a query's
               join graph, its join edges by table and column; on JOB that gives
               exactly the 33 numbered templates, and STATS-CEB has no names to go by.

  python scripts/splits.py job
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from featurize import sets
from run_queries import ROOT, WORKLOADS
from subplans import parse

FRACS = {"train": 0.7, "val": 0.1, "test": 0.2}


def random_split(qids, seed):
    order = np.random.default_rng(seed).permutation(len(qids))
    n_train = round(FRACS["train"] * len(qids))
    n_val = round(FRACS["val"] * len(qids))
    side = np.array(["test"] * len(qids), dtype=object)
    side[order[:n_train]] = "train"
    side[order[n_train:n_train + n_val]] = "val"
    return side


def template_split(templates, seed):
    """Fill train, then val, with whole shuffled templates; the rest is test."""
    keys = sorted(set(templates))
    keys = [keys[i] for i in np.random.default_rng(seed).permutation(len(keys))]
    size = pd.Series(templates).value_counts()
    side, used = {}, 0
    for k in keys:
        frac = used / len(templates)
        side[k] = "train" if frac < FRACS["train"] else \
            "val" if frac < FRACS["train"] + FRACS["val"] else "test"
        used += size[k]
    return np.array([side[t] for t in templates], dtype=object)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("workload", choices=WORKLOADS)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    queries = sorted((q, s) for q, s, _ in WORKLOADS[args.workload][1]())
    qids = [q for q, _ in queries]
    df = pd.DataFrame({"qid": qids})
    df["template"] = [" ".join(sets(p, p[0])[1]) for p in (parse(s) for _, s in queries)]
    df["random"] = random_split(qids, args.seed)
    df["by_template"] = template_split(list(df["template"]), args.seed)

    out = args.out or ROOT / "results/splits" / f"{args.workload}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    print(f"{out}: {len(df)} queries, {df.template.nunique()} templates")
    for col in ["random", "by_template"]:
        print(f"  {col}:", df[col].value_counts().to_dict())


if __name__ == "__main__":
    main()
