"""Train Bao on the random split's train queries, then time it on the test queries.

Training follows Bao's own run_queries.py: 500 train queries drawn with replacement
(seed 42); the first 25 run with Postgres's plan to seed Bao's experience, then Bao
retrains before every further 25 and picks the plan for each. Then rewards are turned off,
so the model is frozen, and each test query runs like run_queries.py (3 warm-ups, 3 timed
runs, 300 s timeout) with Bao choosing. There is no separate EXPLAIN: Bao plans every
arm again for EXPLAIN without freeing the first round, which ran JOB 29c out of memory.
The arm Bao picked is read from its log line instead (client_min_messages = log).
--test-only skips training and times the test queries with the server's current model.

Needs the Bao server running from a clone of BaoForPostgreSQL (the commit in
docker/Dockerfile), with ListenOn = 0.0.0.0 in bao.cfg so the container can reach it,
and the server started with pg_bao loaded before pg_hint_plan:
  ALTER SYSTEM SET shared_preload_libraries = pg_bao, pg_hint_plan; then restart.
pg_bao takes the server's address as an IP (inet_pton), so --bao-host is the host's
address as the container sees it: getent hosts host.docker.internal inside it.

  python scripts/run_bao.py stats_ceb --server ~/lqo-bao/bao_server
"""
import argparse
import os
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import psycopg

from run_queries import ROOT, WORKLOADS, run_one

CHUNK, DRAWS = 25, 500


def bao(conn, select, reward, host):
    with conn.cursor() as cur:
        for k, v in [("enable_bao", select or reward), ("enable_bao_selection", select),
                     ("enable_bao_rewards", reward), ("bao_num_arms", 5),
                     ("bao_host", host), ("bao_port", 9381)]:
            cur.execute(f"SET {k} = '{str(v).lower()}'")


def train_query(conn, sql, timeout_s, select, host):
    """One run that reports its time to Bao. Returns seconds, or None on timeout."""
    bao(conn, select, True, host)
    t = time.time()
    try:
        with conn.cursor() as cur:
            cur.execute(f"SET statement_timeout = '{timeout_s}s'")
            cur.execute(sql)
            cur.fetchall()
        return time.time() - t
    except psycopg.errors.QueryCanceled:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("workload", choices=WORKLOADS)
    ap.add_argument("--server", type=Path, required=True, help="Bao's bao_server folder")
    ap.add_argument("--warmups", type=int, default=3)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--port", type=int, default=5433)
    ap.add_argument("--bao-host", default="192.168.65.254", help="Docker Desktop's address for the host")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--test-only", action="store_true", help="skip training")
    args = ap.parse_args()

    db, loader = WORKLOADS[args.workload]
    split = pd.read_parquet(ROOT / "results/splits" / f"{args.workload}.parquet").set_index("qid")["random"]
    queries = [(q, s) for q, s, _ in loader()]
    train = [(q, s) for q, s in queries if split[q] == "train"]
    test = [(q, s) for q, s in queries if split[q] == "test"]
    out = args.out or ROOT / "results/bao" / f"{args.workload}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    pw = os.environ.get("PGPASSWORD", "postgres")
    dsn = f"host=127.0.0.1 port={args.port} dbname={db} user=postgres password={pw}"

    random.seed(42)
    draws = [] if args.test_only else random.choices(train, k=DRAWS)
    log = []
    with psycopg.connect(dsn, autocommit=True) as conn:
        arms = []
        conn.add_notice_handler(lambda d: d.message_primary.startswith("Bao planning selected arm")
                                and arms.append(int(d.message_primary.split()[4].rstrip(","))))
        for i, (qid, sql) in enumerate(draws):
            if i and i % CHUNK == 0:
                subprocess.run([sys.executable, "baoctl.py", "--retrain"], cwd=args.server, check=True)
            s = train_query(conn, sql, args.timeout, select=i >= CHUNK, host=args.bao_host)
            log.append({"i": i, "qid": qid, "s": s})
            print(f"train {i:3d} {qid:6s} {'timeout' if s is None else f'{s:8.2f} s'}", flush=True)
            pd.DataFrame(log).to_parquet(out.with_name(out.stem + "_train.parquet"), index=False)

        rows = []
        for qid, sql in test:
            bao(conn, True, False, args.bao_host)
            # run_one resets every setting when it finishes, so Bao is set again per query
            with conn.cursor() as cur:
                cur.execute("SET client_min_messages = log")
            arms.clear()
            _, ms, to = run_one(conn, sql, args.warmups, args.runs, args.timeout, explain=False)
            med = statistics.median(ms) if ms and not to else None
            rows.append({"qid": qid, "median_ms": med, "runs_ms": ms, "timed_out": to, "arms": list(arms)})
            print(f"test  {qid:6s} {'timeout' if to else f'{med:10.1f} ms'}", flush=True)
            pd.DataFrame(rows).to_parquet(out, index=False)
    print(f"wrote {len(rows)} rows to {out}")


if __name__ == "__main__":
    main()
