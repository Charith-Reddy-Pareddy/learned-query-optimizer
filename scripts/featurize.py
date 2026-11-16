"""Encode each sub-plan as MSCN-style sets: the tables it reads and the joins it makes.

Every table and every join edge in the workload gets an id; a sub-plan becomes the
list of ids of its own. Joins are named by table and column, not alias, so the same
edge in two queries gets the same id. Predicates are not encoded yet.

  python scripts/featurize.py stats_ceb
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from run_queries import ROOT, WORKLOADS
from subplans import parse


def sets(parsed, rels):
    """Tables and join edges of the sub-plan on rels, the joins the same as subplan_sql makes."""
    tables, classes, _ = parsed
    rels = set(rels)
    tbls = sorted(tables[r] for r in rels)
    joins = []
    for c in classes:
        cols = sorted(x for x in c if x[0] in rels)
        for a, b in zip(cols, cols[1:]):
            joins.append("=".join(sorted(f"{tables[x[0]]}.{x[1]}" for x in (a, b))))
    return tbls, sorted(joins)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("workload", choices=WORKLOADS)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    parsed = {q: parse(s) for q, s, _ in WORKLOADS[args.workload][1]()}
    subs = pd.read_parquet(ROOT / "results/subplans" / f"{args.workload}.parquet")
    named = [sets(parsed[q], r.split()) for q, r in zip(subs.qid, subs.rels)]

    vocab = {"tables": sorted({t for ts, _ in named for t in ts}),
             "joins": sorted({j for _, js in named for j in js})}
    ids = {k: {v: i for i, v in enumerate(vs)} for k, vs in vocab.items()}
    feats = subs[["qid", "kind", "pos"]].copy()
    feats["tables"] = [[ids["tables"][t] for t in ts] for ts, _ in named]
    feats["joins"] = [[ids["joins"][j] for j in js] for _, js in named]

    out = args.out or ROOT / "results/features" / f"{args.workload}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    feats.to_parquet(out, index=False)
    out.with_suffix(".vocab.json").write_text(json.dumps(vocab, indent=1))
    print(f"{out}: {len(feats)} sub-plans, {len(vocab['tables'])} tables, "
          f"{len(vocab['joins'])} join edges")


if __name__ == "__main__":
    main()
