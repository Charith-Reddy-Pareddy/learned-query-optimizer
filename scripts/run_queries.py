"""Run a workload against the server and log latencies and plans to Parquet.

For each query: EXPLAIN (FORMAT JSON) for the chosen plan, --warmups untimed
runs, then --runs timed runs. A timeout stops that query's remaining runs.

  python scripts/run_queries.py job --out results/job_vanilla.parquet
  python scripts/run_queries.py stats_ceb --runs 3 --timeout 300
"""
import argparse
import json
import os
import statistics
import time
from pathlib import Path

import pandas as pd
import psycopg

ROOT = Path(__file__).resolve().parent.parent
JOB_DIR = ROOT / "data/job"
CEB_FILE = ROOT / "data/cardest-bench/workloads/stats_CEB/stats_CEB.sql"


def load_job():
    for p in sorted(JOB_DIR.glob("*.sql")):
        if p.stem[0].isdigit():
            yield p.stem, p.read_text(), None


def load_ceb():
    with open(CEB_FILE) as f:
        lines = [l.strip() for l in f if l.strip()]
    for i, line in enumerate(lines, 1):
        n, sql = line.split("||", 1)
        yield f"q{i:03d}", sql, int(n)


WORKLOADS = {"job": ("imdb", load_job), "stats_ceb": ("stats", load_ceb)}


def timed(cur, sql):
    t0 = time.perf_counter()
    cur.execute(sql)
    cur.fetchall()
    return (time.perf_counter() - t0) * 1000


def run_one(conn, sql, warmups, runs, timeout_s):
    with conn.cursor() as cur:
        cur.execute(f"SET statement_timeout = '{timeout_s}s'")
        plan, ms = None, []
        try:
            # planning counts toward statement_timeout too (29a-c plan slowly)
            cur.execute("EXPLAIN (FORMAT JSON) " + sql)
            plan = cur.fetchone()[0][0]["Plan"]
            for _ in range(warmups):
                timed(cur, sql)
            for _ in range(runs):
                ms.append(timed(cur, sql))
        except psycopg.errors.QueryCanceled:
            return plan, ms, True
    return plan, ms, False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("workload", choices=WORKLOADS)
    ap.add_argument("--warmups", type=int, default=1)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--timeout", type=int, default=300, help="seconds per run")
    ap.add_argument("--only", nargs="*", help="query ids to run, e.g. 1a 2b")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--port", type=int, default=5433)
    args = ap.parse_args()

    db, loader = WORKLOADS[args.workload]
    out = args.out or ROOT / f"results/{args.workload}_vanilla.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    pw = os.environ.get("PGPASSWORD", "postgres")
    dsn = f"host=127.0.0.1 port={args.port} dbname={db} user=postgres password={pw}"

    rows = []
    with psycopg.connect(dsn, autocommit=True) as conn:
        for qid, sql, true_rows in loader():
            if args.only and qid not in args.only:
                continue
            plan, ms, to = run_one(conn, sql, args.warmups, args.runs, args.timeout)
            med = statistics.median(ms) if ms and not to else None
            rows.append({
                "qid": qid, "median_ms": med, "runs_ms": ms, "timed_out": to,
                "est_rows": plan and plan["Plan Rows"],
                "est_cost": plan and plan["Total Cost"],
                "true_rows": true_rows, "plan": plan and json.dumps(plan),
            })
            print(f"{qid:6s} {'timeout' if to else f'{med:10.1f} ms'}", flush=True)
            # rewrite each time so an overnight run keeps what finished
            pd.DataFrame(rows).to_parquet(out, index=False)
    print(f"wrote {len(rows)} rows to {out}")


if __name__ == "__main__":
    main()
