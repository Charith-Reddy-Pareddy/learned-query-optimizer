"""Record which relation sets the planner asks estimates for, in order.

The patch appends to two files in the data directory for every EXPLAIN. We read only
what this EXPLAIN added, so the files never need clearing.

  python scripts/plan_log.py stats_ceb q019
"""
import argparse
import os
import re

import psycopg

from run_queries import WORKLOADS

SINGLE, JOIN = "single_tbl_est_record.txt", "join_est_record_job.txt"
REL = re.compile(r"RELOPTINFO \(([^)]*)\): rows=(\d+)")


def size(cur, f):
    cur.execute("SELECT size FROM pg_stat_file(%s, true)", (f,))
    return cur.fetchone()[0] or 0


def new_text(cur, f, start):
    n = size(cur, f) - start
    if n <= 0:
        return ""
    cur.execute("SELECT pg_read_file(%s, %s, %s)", (f, start, n))
    text = cur.fetchone()[0]
    # SQL_ASCII databases hand text back as bytes
    return text.decode(errors="replace") if isinstance(text, bytes) else text


def parse_singles(text):
    return [(frozenset(m[1].split()), int(m[2])) for m in REL.finditer(text)]


def parse_joins(text):
    """Each record names the two sides. The set being estimated is their union."""
    sides = [frozenset(m[1].split()) for m in REL.finditer(text)]
    return [(a, b) for a, b in zip(sides[::2], sides[1::2])]


def capture(cur, sql, gucs=()):
    """EXPLAIN sql once and return (singles, joins) in the order they were asked for.

    gucs (name, value) are set only around the EXPLAIN: with injection on, even the
    pg_stat_file queries here would be sized by the patch and use up estimates.
    """
    s0, j0 = size(cur, SINGLE), size(cur, JOIN)
    gucs = [("print_single_tbl_queries", "on"), ("print_sub_queries", "on"), *gucs]
    try:
        for k, v in gucs:
            cur.execute(f"SET {k} = '{v}'")
        cur.execute("EXPLAIN " + sql)
        cur.fetchall()
    finally:
        for k, _ in gucs:
            cur.execute(f"RESET {k}")
    return parse_singles(new_text(cur, SINGLE, s0)), parse_joins(new_text(cur, JOIN, j0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("workload", choices=WORKLOADS)
    ap.add_argument("qid")
    ap.add_argument("--port", type=int, default=5433)
    args = ap.parse_args()

    db, loader = WORKLOADS[args.workload]
    sql = next(s for q, s, _ in loader() if q == args.qid)
    pw = os.environ.get("PGPASSWORD", "postgres")
    dsn = f"host=127.0.0.1 port={args.port} dbname={db} user=postgres password={pw}"
    with psycopg.connect(dsn, autocommit=True) as conn, conn.cursor() as cur:
        singles, joins = capture(cur, sql)
    for rels, rows in singles:
        print(" ".join(sorted(rels)), rows)
    for a, b in joins:
        print(" ".join(sorted(a | b)), "<-", " ".join(sorted(a)), "+", " ".join(sorted(b)))


if __name__ == "__main__":
    main()
