"""List every estimate the planner asks for in a workload, with a COUNT query for each.

One row per request: qid, kind (single or join), pos (its line in the estimate file
for that kind), rels, and sql. The true counts come later from running sql.

  python scripts/enumerate_subplans.py stats_ceb
  python scripts/enumerate_subplans.py job --out results/subplans/job.parquet
"""
import argparse
import os
from pathlib import Path

import pandas as pd
import psycopg

from plan_log import capture
from run_queries import ROOT, WORKLOADS
from subplans import parse, subplan_sql


def enumerate_query(cur, qid, sql):
    parsed = parse(sql)
    singles, joins = capture(cur, sql)
    reqs = [("single", rels) for rels, _ in singles] + [("join", a | b) for a, b in joins]
    pos = {"single": 0, "join": 0}
    for kind, rels in reqs:
        yield qid, kind, pos[kind], " ".join(sorted(rels)), subplan_sql(parsed, rels)
        pos[kind] += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("workload", choices=WORKLOADS)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--port", type=int, default=5433)
    args = ap.parse_args()

    db, loader = WORKLOADS[args.workload]
    pw = os.environ.get("PGPASSWORD", "postgres")
    dsn = f"host=127.0.0.1 port={args.port} dbname={db} user=postgres password={pw}"
    rows = []
    with psycopg.connect(dsn, autocommit=True) as conn, conn.cursor() as cur:
        for qid, sql, _ in loader():
            rows += enumerate_query(cur, qid, sql)
    df = pd.DataFrame(rows, columns=["qid", "kind", "pos", "rels", "sql"])

    out = args.out or ROOT / "results/subplans" / f"{args.workload}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    per_q = df.groupby("qid").size()
    print(f"{out}: {len(df)} requests over {len(per_q)} queries "
          f"({(df.kind == 'join').sum()} joins), max {per_q.max()} for {per_q.idxmax()}")


if __name__ == "__main__":
    main()
