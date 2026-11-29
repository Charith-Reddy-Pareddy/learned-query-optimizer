"""Per-query estimate lists for injection, from true counts, Postgres or a trained model.

Each list follows the order the planner asks (results/subplans: kind, pos), so inject.py
can hand it out by position. Sub-plans without a value (no true count, or no prediction
because training dropped rows without a count) fall back to Postgres's own estimate.

--check plans every query with the injected numbers and confirms the planner still asks
for the same relation sets in the same order. If it did not, positions would point at
the wrong sub-plans.

  python scripts/estimates.py stats_ceb true --check
  python scripts/estimates.py job lightgbm --split random
"""
import argparse
import os

import numpy as np
import pandas as pd
import psycopg

from inject import put
from plan_log import capture
from qerror import MODELS
from run_queries import ROOT, WORKLOADS

KEY = ["qid", "kind", "pos"]
RES = ROOT / "results"


def table(workload, source, split=None):
    """One row per sub-plan request with its estimate in column est."""
    subs = pd.read_parquet(RES / "subplans" / f"{workload}.parquet")
    pg = pd.read_parquet(RES / "pg_est" / f"{workload}.parquet").set_index("sql")["est"]
    if source == "postgres":
        est = subs["sql"].map(pg)
    elif source == "true":
        counts = pd.read_parquet(RES / "true_counts" / f"{workload}.parquet").set_index("sql")["count"]
        est = subs["sql"].map(counts)
    else:
        preds = pd.concat([pd.read_parquet(RES / d / f"{workload}.parquet") for d in MODELS])
        preds = preds[(preds["model"] == source) & (preds["split"] == split)]
        subs = subs[subs["qid"].isin(preds["qid"])]
        est = subs[KEY].merge(preds, on=KEY, how="left")["pred"].pipe(np.exp).to_numpy()
    est = pd.Series(np.asarray(est, dtype=float), index=subs.index)
    return subs.assign(est=est.fillna(subs["sql"].map(pg)), filled=est.isna())


def lists(df):
    """{qid: (singles, joins)} in request order."""
    out = {}
    for qid, g in df.sort_values(KEY).groupby("qid"):
        out[qid] = (g.loc[g["kind"] == "single", "est"].tolist(), g.loc[g["kind"] == "join", "est"].tolist())
    return out


def asked(cur, sql, singles, joins):
    """The relation sets the planner asks for while planning sql with these estimates injected."""
    tag = os.getpid()
    gucs = [("ml_cardest_enabled", "on"), ("query_no", 0), ("ml_cardest_fname", put(cur, f"{tag}_s.txt", singles)),
            ("ml_joinest_enabled", "on"), ("join_est_no", 0), ("ml_joinest_fname", put(cur, f"{tag}_j.txt", joins))]
    s, j = capture(cur, sql, gucs)
    return [" ".join(sorted(r)) for r, _ in s] + [" ".join(sorted(a | b)) for a, b in j]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("workload", choices=WORKLOADS)
    ap.add_argument("source", help="true, postgres, lightgbm, xgboost or mscn")
    ap.add_argument("--split", default="random", help="for a model: whose test queries")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--port", type=int, default=5433)
    args = ap.parse_args()

    df = table(args.workload, args.source, args.split)
    est = lists(df)
    print(f"{args.source}: {len(est)} queries, {len(df)} estimates, {int(df['filled'].sum())} from Postgres")
    if not args.check:
        return
    db, loader = WORKLOADS[args.workload]
    sqls = {q: s for q, s, _ in loader()}
    want = df.assign(j=df["kind"] == "join").sort_values(["qid", "j", "pos"]).groupby("qid")["rels"].apply(list)
    pw = os.environ.get("PGPASSWORD", "postgres")
    dsn = f"host=127.0.0.1 port={args.port} dbname={db} user=postgres password={pw}"
    bad = []
    with psycopg.connect(dsn, autocommit=True) as conn, conn.cursor() as cur:
        for qid, (s, j) in est.items():
            if asked(cur, sqls[qid], s, j) != want[qid]:
                bad.append(qid)
    print(f"order unchanged in {len(est) - len(bad)} of {len(est)} queries" + (f"; changed: {bad}" if bad else ""))


if __name__ == "__main__":
    main()
