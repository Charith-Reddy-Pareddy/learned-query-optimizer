"""Run the COUNT query for every sub-plan and save the true cardinalities.

Same SQL is run once even when several queries ask for it. Results are flushed to
<out> every --every queries; a rerun skips SQL already in there, so it can be
stopped and resumed. Timed-out SQL is kept with count missing; --retry reruns it.

  python scripts/true_counts.py stats_ceb
  python scripts/true_counts.py job --jobs 6 --skip 29a 29b 29c
"""
import argparse
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import psycopg

from run_queries import ROOT, WORKLOADS


def counter(dsn, timeout):
    """Return run(sql) that uses one connection per thread."""
    local = threading.local()

    def run(sql):
        if not hasattr(local, "conn"):
            local.conn = psycopg.connect(dsn, autocommit=True)
            local.conn.execute(f"SET statement_timeout = '{timeout}s'")
        conn = local.conn
        t = time.perf_counter()
        try:
            n = conn.execute(sql).fetchone()[0]
        except psycopg.errors.QueryCanceled:
            n = None
        return sql, n, (time.perf_counter() - t) * 1000
    return run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("workload", choices=WORKLOADS)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--timeout", type=int, default=60, help="seconds per COUNT")
    ap.add_argument("--jobs", type=int, default=4, help="parallel connections")
    ap.add_argument("--every", type=int, default=500)
    ap.add_argument("--limit", type=int, help="stop after this many new queries")
    ap.add_argument("--skip", nargs="*", default=[], help="qids to leave for later")
    ap.add_argument("--retry", action="store_true", help="rerun earlier timeouts")
    ap.add_argument("--port", type=int, default=5433)
    args = ap.parse_args()

    out = args.out or ROOT / "results/true_counts" / f"{args.workload}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = pd.read_parquet(out) if out.exists() else pd.DataFrame(columns=["sql", "count", "ms"])
    if args.retry:
        done = done[done["count"].notna()]
    subs = pd.read_parquet(ROOT / "results/subplans" / f"{args.workload}.parquet")
    subs = subs[~subs.qid.isin(args.skip)]
    seen = set(done.sql)
    todo = [s for s in subs.sql.unique() if s not in seen][:args.limit]
    print(f"{len(done)} done, {len(todo)} to run")

    db = WORKLOADS[args.workload][0]
    pw = os.environ.get("PGPASSWORD", "postgres")
    dsn = f"host=127.0.0.1 port={args.port} dbname={db} user=postgres password={pw}"
    run = counter(dsn, args.timeout)
    rows, t0 = [], time.time()

    def flush():
        nonlocal done, rows
        done = pd.concat([done, pd.DataFrame(rows, columns=done.columns)], ignore_index=True)
        done["count"] = done["count"].astype("Int64")
        done.to_parquet(out, index=False)
        rows = []

    with ThreadPoolExecutor(args.jobs) as pool:
        for k, row in enumerate(pool.map(run, todo), 1):
            rows.append(row)
            if k % args.every == 0:
                flush()
                print(f"{k}/{len(todo)}  {time.time() - t0:.0f}s", flush=True)
    flush()
    print(f"{out}: {len(done)} counts, {int(done['count'].isna().sum())} timed out")


if __name__ == "__main__":
    main()
