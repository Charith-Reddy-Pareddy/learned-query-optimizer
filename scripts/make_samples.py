"""Keep a fixed random sample of each table, for MSCN-style sample bitmaps.

sample.<table> holds up to --rows rows of <table> plus sid, the row's position
(0..rows-1) in the bitmap. Small tables are copied whole. BERNOULLI with a fixed
seed thins the big tables first, then rows are picked by md5(ctid), so a rebuild
on the same data gives the same sample.

  python scripts/make_samples.py stats
  python scripts/make_samples.py imdb --rows 1000 --seed 7
"""
import argparse
import os

import psycopg


def build(cur, table, n, rows, seed):
    pct = min(100.0, 100.0 * 3 * rows / max(n, 1))
    cur.execute(f"DROP TABLE IF EXISTS sample.{table}")
    cur.execute(f"""
        CREATE TABLE sample.{table} AS
        SELECT row_number() OVER (ORDER BY h) - 1 AS sid, s.*
        FROM (SELECT md5(ctid::text) AS h, t.*
              FROM public.{table} t TABLESAMPLE BERNOULLI ({pct}) REPEATABLE ({seed})
              ORDER BY h LIMIT {rows}) s""")
    cur.execute(f"ALTER TABLE sample.{table} DROP COLUMN h")
    cur.execute(f"SELECT count(*) FROM sample.{table}")
    return cur.fetchone()[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("db", choices=["imdb", "stats"])
    ap.add_argument("--rows", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--port", type=int, default=5433)
    args = ap.parse_args()

    pw = os.environ.get("PGPASSWORD", "postgres")
    dsn = f"host=127.0.0.1 port={args.port} dbname={args.db} user=postgres password={pw}"
    with psycopg.connect(dsn, autocommit=True) as conn, conn.cursor() as cur:
        cur.execute("CREATE SCHEMA IF NOT EXISTS sample")
        cur.execute("""SELECT relname, reltuples::bigint FROM pg_class c
                       JOIN pg_namespace n ON n.oid = relnamespace
                       WHERE nspname = 'public' AND relkind = 'r' ORDER BY relname""")
        for table, n in cur.fetchall():
            table = table.decode() if isinstance(table, bytes) else table  # SQL_ASCII db
            print(f"{table}: {build(cur, table, n, args.rows, args.seed)} of ~{n}")


if __name__ == "__main__":
    main()
