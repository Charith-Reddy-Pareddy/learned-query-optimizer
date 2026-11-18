"""Encode each sub-plan as MSCN-style sets: the tables it reads and the joins it makes.

Every table and every join edge in the workload gets an id; a sub-plan becomes the
list of ids of its own. Joins are named by table and column, not alias, so the same
edge in two queries gets the same id.

Each table also gets a sample bitmap: which rows of sample.<table> (make_samples.py)
pass that table's own filters, packed to bytes, bit i for sid i. bitmaps[k] goes
with tables[k].

  python scripts/featurize.py stats_ceb
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import psycopg

from run_queries import ROOT, WORKLOADS
from subplans import parse

ROWS = 1000


def bitmap(cur, cache, table, alias, preds):
    """Packed bits of the sample rows of table that pass preds (written with alias)."""
    key = (table, alias, tuple(preds))
    if key not in cache:
        where = " WHERE " + " AND ".join(preds) if preds else ""
        cur.execute(f"SELECT sid FROM sample.{table} AS {alias}{where}")
        bits = np.zeros(ROWS, dtype=np.uint8)
        bits[[r[0] for r in cur.fetchall()]] = 1
        cache[key] = np.packbits(bits).tobytes()
    return cache[key]


def order(parsed, rels):
    """Aliases of rels in table-name order, the order of the tables list."""
    return sorted(rels, key=lambda r: (parsed[0][r], r))


def sets(parsed, rels):
    """Tables and join edges of the sub-plan on rels, the joins the same as subplan_sql makes."""
    tables, classes, _ = parsed
    rels = set(rels)
    tbls = [tables[r] for r in order(parsed, rels)]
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
    ap.add_argument("--port", type=int, default=5433)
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

    db = WORKLOADS[args.workload][0]
    pw = os.environ.get("PGPASSWORD", "postgres")
    dsn = f"host=127.0.0.1 port={args.port} dbname={db} user=postgres password={pw}"
    cache = {}
    with psycopg.connect(dsn, autocommit=True) as conn, conn.cursor() as cur:
        feats["bitmaps"] = [
            [bitmap(cur, cache, parsed[q][0][a], a,
                    [p for used, p in parsed[q][2] if used == {a}])
             for a in order(parsed[q], r.split())]
            for q, r in zip(subs.qid, subs.rels)]

    out = args.out or ROOT / "results/features" / f"{args.workload}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    feats.to_parquet(out, index=False)
    out.with_suffix(".vocab.json").write_text(json.dumps(vocab, indent=1))
    print(f"{out}: {len(feats)} sub-plans, {len(vocab['tables'])} tables, "
          f"{len(vocab['joins'])} join edges, {len(cache)} distinct bitmaps")


if __name__ == "__main__":
    main()
