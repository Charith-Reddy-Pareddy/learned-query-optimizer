"""Encode each sub-plan as MSCN-style sets: the tables it reads and the joins it makes.

Every table and every join edge in the workload gets an id; a sub-plan becomes the
list of ids of its own. Joins are named by table and column, not alias, so the same
edge in two queries gets the same id.

Each table also gets a sample bitmap: which rows of sample.<table> (make_samples.py)
pass that table's own filters, packed to bytes, bit i for sid i. bitmaps[k] goes
with tables[k].

Comparisons of a column with a number or timestamp also go in as MSCN predicates:
column id, operator id, and the value scaled by the column's min and max over the
full table (BETWEEN becomes >= and <=). Other filters are only in the bitmaps.

  python scripts/featurize.py stats_ceb
"""
import argparse
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import psycopg

from run_queries import ROOT, WORKLOADS
from subplans import parse

ROWS = 1000
OPS = ["=", "!=", "<", "<=", ">", ">="]
LIT = r"(-?[\d.]+|'[^']*'::timestamp)"
CMP = re.compile(rf"^(\w+)\.(\w+)\s*(<=|>=|!=|<>|=|<|>)\s*{LIT}$")
BETWEEN = re.compile(rf"^(\w+)\.(\w+)\s+BETWEEN\s+{LIT}\s+AND\s+{LIT}$", re.I)


def number(lit):
    if lit.endswith("::timestamp"):
        t = datetime.fromisoformat(lit[1:lit.index("'", 1)])
        return t.replace(tzinfo=timezone.utc).timestamp()
    return float(lit)


def comparisons(pred):
    """[(alias, column, op, value)] for a numeric comparison or BETWEEN, else []."""
    if m := CMP.match(pred.strip()):
        op = "!=" if m[3] == "<>" else m[3]
        return [(m[1].lower(), m[2].lower(), op, number(m[4]))]
    if m := BETWEEN.match(pred.strip()):
        a, c = m[1].lower(), m[2].lower()
        return [(a, c, ">=", number(m[3])), (a, c, "<=", number(m[4]))]
    return []


def col_range(cur, cache, table, col):
    """(min, max) of table.col over the full table, timestamps as epoch seconds."""
    if (table, col) not in cache:
        cur.execute(f"SELECT pg_typeof({col})::text FROM {table} LIMIT 1")
        ts = "timestamp" in str(cur.fetchone()[0])
        x = f"extract(epoch FROM {col})" if ts else col
        cur.execute(f"SELECT min({x})::float8, max({x})::float8 FROM {table}")
        cache[(table, col)] = cur.fetchone()
    return cache[(table, col)]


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

        # every numeric comparison per query, scaled once; a sub-plan keeps those on its rels
        cols, ranges, per_q = {}, {}, {}
        for q, (tables, _, preds) in parsed.items():
            per_q[q] = []
            for _, p in preds:
                for a, c, op, v in comparisons(p):
                    name = f"{tables[a]}.{c}"
                    lo, hi = col_range(cur, ranges, tables[a], c)
                    val = (v - lo) / (hi - lo) if hi > lo else 0.0
                    per_q[q].append((a, cols.setdefault(name, len(cols)), OPS.index(op), val))
    keep = [[x for x in per_q[q] if x[0] in r.split()] for q, r in zip(subs.qid, subs.rels)]
    feats["pred_cols"] = [[x[1] for x in k] for k in keep]
    feats["pred_ops"] = [[x[2] for x in k] for k in keep]
    feats["pred_vals"] = [[x[3] for x in k] for k in keep]
    vocab["pred_cols"], vocab["ops"] = list(cols), OPS

    out = args.out or ROOT / "results/features" / f"{args.workload}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    feats.to_parquet(out, index=False)
    out.with_suffix(".vocab.json").write_text(json.dumps(vocab, indent=1))
    print(f"{out}: {len(feats)} sub-plans, {len(vocab['tables'])} tables, "
          f"{len(vocab['joins'])} join edges, {len(cache)} distinct bitmaps, "
          f"{len(cols)} predicate columns")


if __name__ == "__main__":
    main()
