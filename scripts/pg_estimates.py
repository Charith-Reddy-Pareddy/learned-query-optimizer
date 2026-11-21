"""Postgres's own row estimate for every sub-plan, the baseline for the learned models.

The patch's join log only records the two sides of each join, not the estimate for
their union, so each distinct sub-plan's COUNT query is EXPLAINed instead and the
estimate is the rows of the plan under the Aggregate. Postgres sizes a relation set
once, whatever the join order, so this is the estimate the full query plans with.

  python scripts/pg_estimates.py stats_ceb
  python scripts/pg_estimates.py job --jobs 4
"""
import argparse
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import psycopg

from run_queries import ROOT, WORKLOADS


def explainer(dsn):
    local = threading.local()

    def est(sql):
        if not hasattr(local, "conn"):
            local.conn = psycopg.connect(dsn, autocommit=True)
        plan = local.conn.execute("EXPLAIN (FORMAT JSON) " + sql).fetchone()[0][0]["Plan"]
        return sql, plan["Plans"][0]["Plan Rows"]
    return est


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("workload", choices=WORKLOADS)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--port", type=int, default=5433)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    sqls = pd.read_parquet(ROOT / "results/subplans" / f"{args.workload}.parquet")["sql"].unique()
    db = WORKLOADS[args.workload][0]
    pw = os.environ.get("PGPASSWORD", "postgres")
    dsn = f"host=127.0.0.1 port={args.port} dbname={db} user=postgres password={pw}"
    with ThreadPoolExecutor(args.jobs) as pool:
        rows = list(pool.map(explainer(dsn), sqls))

    out = args.out or ROOT / "results/pg_est" / f"{args.workload}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["sql", "est"]).to_parquet(out, index=False)
    print(f"{out}: {len(rows)} distinct sub-plans")


if __name__ == "__main__":
    main()
