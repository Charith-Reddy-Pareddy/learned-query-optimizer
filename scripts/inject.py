"""Plan a query with our own estimates instead of the planner's.

The patch reads one number per line and hands them out by position: singles in
the order plan_log lists them, then joins in theirs.

The server writes the files itself (COPY). Written from the host through the
./estimates mount, the planner sometimes read the previous query's numbers.

  python scripts/inject.py stats_ceb q019 --joins my_joins.txt
"""
import argparse
import json
import os
from pathlib import Path

import psycopg

from run_queries import WORKLOADS


def put(cur, name, values):
    path = f"/tmp/{name}"
    # COPY takes no bound parameters; float() keeps the inlined text numeric
    nums = ",".join(repr(float(v)) for v in values)
    cur.execute(f"COPY (SELECT unnest(ARRAY[{nums}]::float8[])) TO '{path}'")
    return path


def explain(cur, sql, singles=None, joins=None, analyze=False):
    """EXPLAIN sql with the given estimates; None leaves the planner's own. Returns the JSON plan."""
    tag = os.getpid()
    gucs = []
    if singles is not None:
        gucs += [("ml_cardest_enabled", "on"), ("query_no", 0),
                 ("ml_cardest_fname", put(cur, f"{tag}_single.txt", singles))]
    if joins is not None:
        gucs += [("ml_joinest_enabled", "on"), ("join_est_no", 0),
                 ("ml_joinest_fname", put(cur, f"{tag}_join.txt", joins))]
    try:
        for k, v in gucs:
            cur.execute(f"SET {k} = '{v}'")
        cur.execute(f"EXPLAIN (FORMAT JSON{', ANALYZE' if analyze else ''}) {sql}")
        return cur.fetchone()[0][0]["Plan"]
    finally:
        for k, _ in gucs:
            cur.execute(f"RESET {k}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("workload", choices=WORKLOADS)
    ap.add_argument("qid")
    ap.add_argument("--singles", type=Path, help="file of single-table estimates")
    ap.add_argument("--joins", type=Path, help="file of join estimates")
    ap.add_argument("--port", type=int, default=5433)
    args = ap.parse_args()

    db, loader = WORKLOADS[args.workload]
    sql = next(s for q, s, _ in loader() if q == args.qid)
    read = lambda p: p.read_text().split() if p else None
    pw = os.environ.get("PGPASSWORD", "postgres")
    dsn = f"host=127.0.0.1 port={args.port} dbname={db} user=postgres password={pw}"
    with psycopg.connect(dsn, autocommit=True) as conn, conn.cursor() as cur:
        plan = explain(cur, sql, read(args.singles), read(args.joins))
    print(json.dumps(plan, indent=1))


if __name__ == "__main__":
    main()
