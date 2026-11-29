"""Pick a plan per query by cost and by how much that cost moves with the estimate's uncertainty.

Three estimate sets come from the LightGBM quantile models on one split's test queries:
mid (q50), low (q10 - k) and high (q90 + k), with k the calibrated widening from
results/uncertainty/<workload>_calibrated.csv. Candidates are the plans the planner picks
under each set, plus the stock plan. Each candidate is forced with pg_hint_plan and costed
under every set. With a plan forced the planner asks for fewer join sets than usual, so
the estimates are matched to what it asks by relation set, not by position.

score = mean log cost + alpha * (max log cost - min log cost); alpha 0 is plain cost and a
larger alpha prefers plans whose cost holds up if the estimates are off.

--time then runs stock and every plan some alpha picked (forced, with the estimates it was
picked under) and reports total runtime per alpha next to stock's.

  python scripts/select_plan.py stats_ceb --split random
  python scripts/select_plan.py stats_ceb --split random --time

Ablations (output names get a suffix): --no-widen sets k to 0, --no-stock drops the stock
plan from the candidates (it is still timed as the reference), --intervals ensemble takes
the sets from the MSCN seed ensemble instead: mean and mean -/+ k std, k from the same file.
"""
import argparse
import os
import statistics

import numpy as np
import pandas as pd
import psycopg

from end_to_end import shape
from inject import put
from plan_log import capture
from run_queries import ROOT, WORKLOADS, run_one
from uncertainty import ensemble

RES = ROOT / "results"
SETS = ["mid", "low", "high"]
ALPHAS = [0, 0.25, 0.5, 1, 2, 4]
JOINS = {"Hash Join": "HashJoin", "Merge Join": "MergeJoin", "Nested Loop": "NestLoop"}
SCANS = {"Seq Scan": "SeqScan", "Index Scan": "IndexScan", "Index Only Scan": "IndexOnlyScan",
         "Bitmap Heap Scan": "BitmapScan"}


def estimate_sets(workload, split, intervals="quantile", widen=True):
    """{qid: {set: {rel set: estimate}}} for the split's test queries."""
    subs = pd.read_parquet(RES / "subplans" / f"{workload}.parquet")
    pg = pd.read_parquet(RES / "pg_est" / f"{workload}.parquet").set_index("sql")["est"]
    cal = pd.read_csv(RES / "uncertainty" / f"{workload}_calibrated.csv")
    k = cal.loc[(cal["split"] == split) & (cal["method"] == intervals), "k"].item() if widen else 0
    if intervals == "quantile":
        q = pd.read_parquet(RES / "quantile" / f"{workload}.parquet")
    else:  # std as calibrate.py takes it
        q = ensemble(RES, workload, [7, 8, 9, 10, 11]).drop(columns="count")
        q["std"] = np.maximum((q["hi"] - q["mean"]) / 1.28, 1e-6)
    q = q[q["split"] == split]
    df = subs[subs["qid"].isin(q["qid"])].merge(q, on=["qid", "kind", "pos"], how="left")
    fill = df["sql"].map(pg)
    df["key"] = df["rels"].str.split().map(lambda r: " ".join(sorted(r)))
    cols = ([df["q50"], df["q10"] - k, df["q90"] + k] if intervals == "quantile" else
            [df["mean"], df["mean"] - k * df["std"], df["mean"] + k * df["std"]])
    for s, col in zip(SETS, cols):
        df[s] = np.exp(col).fillna(fill)
    return {qid: {s: dict(zip(g["key"], g[s])) for s in SETS} for qid, g in df.groupby("qid")}


def hints(plan):
    """pg_hint_plan text that forces this plan's join order, join methods and scans."""
    out = []

    def walk(p):  # returns (aliases, leading)
        node = p["Node Type"]
        if node in SCANS and "Alias" in p:
            idx = p.get("Index Name") or ""
            out.append(f"{SCANS[node]}({p['Alias']} {idx})".replace(" )", ")"))
            return {p["Alias"]}, p["Alias"]
        kids = [walk(c) for c in p.get("Plans", []) if c.get("Parent Relationship") not in ("InitPlan", "SubPlan")]
        if node in JOINS:
            (a, la), (b, lb) = kids
            rels = " ".join(sorted(a | b))
            out.append(f"{JOINS[node]}({rels})")
            if node == "Nested Loop":  # whether the inner side is cached depends on the estimates too
                memo = any(c["Node Type"] == "Memoize" for c in p["Plans"])
                out.append(f"{'' if memo else 'No'}Memoize({rels})")
            return a | b, f"({la} {lb})"
        return kids[0] if kids else (set(), "")

    _, lead = walk(plan)
    return "/*+ " + " ".join(out + [f"Leading({lead})"]) + " */ "


def plan(cur, sql, singles=None, joins=None):
    """EXPLAIN JSON of sql with these estimate lists injected (None for the planner's own)."""
    tag, gucs = os.getpid(), []
    if singles is not None:
        gucs = [("ml_cardest_enabled", "on"), ("query_no", 0), ("ml_cardest_fname", put(cur, f"{tag}_s.txt", singles)),
                ("ml_joinest_enabled", "on"), ("join_est_no", 0), ("ml_joinest_fname", put(cur, f"{tag}_j.txt", joins))]
    try:
        for k, v in gucs:
            cur.execute(f"SET {k} = '{v}'")
        cur.execute("EXPLAIN (FORMAT JSON) " + sql)
        return cur.fetchone()[0][0]["Plan"]
    finally:
        for k, _ in gucs:
            cur.execute(f"RESET {k}")


def lists(cur, sql, est):
    """The estimates in the order the planner asks for them while planning sql."""
    s, j = capture(cur, sql)
    return ([est[" ".join(sorted(r))] for r, _ in s], [est[" ".join(sorted(a | b))] for a, b in j])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("workload", choices=WORKLOADS)
    ap.add_argument("--split", default="random")
    ap.add_argument("--port", type=int, default=5433)
    ap.add_argument("--time", action="store_true", help="run the picked plans")
    ap.add_argument("--warmups", type=int, default=3)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--intervals", choices=["quantile", "ensemble"], default="quantile")
    ap.add_argument("--no-widen", action="store_true")
    ap.add_argument("--no-stock", action="store_true")
    args = ap.parse_args()
    args.out = RES / "selector" / (f"{args.workload}_{args.split}" + ("_ensemble" if args.intervals == "ensemble" else "")
                                   + ("_nowiden" if args.no_widen else "") + ("_nostock" if args.no_stock else ""))
    if args.time:
        return time_picks(args)

    sets = estimate_sets(args.workload, args.split, args.intervals, not args.no_widen)
    db, loader = WORKLOADS[args.workload]
    pw = os.environ.get("PGPASSWORD", "postgres")
    dsn = f"host=127.0.0.1 port={args.port} dbname={db} user=postgres password={pw}"
    rows = []
    with psycopg.connect(dsn, autocommit=True) as conn, conn.cursor() as cur:
        for qid, sql, _ in loader():
            if qid not in sets:
                continue
            stock = plan(cur, sql)
            cands = {} if args.no_stock else {"stock": stock}
            for s in SETS:
                cands[s] = plan(cur, sql, *lists(cur, sql, sets[qid][s]))
            seen = {}
            for name, p in cands.items():
                seen.setdefault(shape(p), (name, p))
            todo = list(seen.values()) + ([("stock", stock)] if args.no_stock else [])
            for name, p in todo:
                hinted = hints(p) + sql
                own = () if name == "stock" else lists(cur, hinted, sets[qid][name])
                forced = shape(plan(cur, hinted, *own)) == shape(p)  # under the estimates it was picked with
                cost = {s: plan(cur, hinted, *lists(cur, hinted, sets[qid][s]))["Total Cost"] for s in SETS}
                rows.append({"qid": qid, "cand": name, "forced": forced, "hint": hints(p), **cost})
            print(f"{qid:6s} {len(seen)} candidates", flush=True)

    df = pd.DataFrame(rows)
    logc = np.log(df[SETS].clip(lower=1))
    df["mean"], df["spread"] = logc.mean(axis=1), logc.max(axis=1) - logc.min(axis=1)
    ok = (df["cand"] != "stock") | (not args.no_stock)  # with --no-stock the stock row is only the reference
    for a in ALPHAS:
        score = (df["mean"] + a * df["spread"]).where(ok)
        df[f"pick_{a}"] = score == score.groupby(df["qid"]).transform("min")
    out = args.out.with_suffix(".parquet")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    print(f"{int((~df['forced']).sum())} of {len(df)} candidates not forced exactly")
    for a in ALPHAS:
        picked = df[df[f"pick_{a}"]].groupby("qid").head(1)
        print(f"alpha {a:<4}: " + ", ".join(f"{c} {n}" for c, n in picked["cand"].value_counts().items()))


def time_picks(args):
    out = args.out
    df = pd.read_parquet(f"{out}.parquet")
    picks = [f"pick_{a}" for a in ALPHAS]
    todo = df[df[picks].any(axis=1) | (df["cand"] == "stock")]
    sets = estimate_sets(args.workload, args.split, args.intervals, not args.no_widen)
    db, loader = WORKLOADS[args.workload]
    sqls = {q: s for q, s, _ in loader()}
    pw = os.environ.get("PGPASSWORD", "postgres")
    dsn = f"host=127.0.0.1 port={args.port} dbname={db} user=postgres password={pw}"
    rows = []
    with psycopg.connect(dsn, autocommit=True) as conn:
        for r in todo.itertuples():
            hinted = r.hint + sqls[r.qid]
            with conn.cursor() as cur:
                est = None if r.cand == "stock" else lists(cur, hinted, sets[r.qid][r.cand])
            _, ms, to = run_one(conn, hinted, args.warmups, args.runs, args.timeout, est)
            med = statistics.median(ms) if ms and not to else None
            rows.append({"qid": r.qid, "cand": r.cand, "median_ms": med, "runs_ms": ms, "timed_out": to})
            print(f"{r.qid:6s} {r.cand:5s} {'timeout' if to else f'{med:10.1f} ms'}", flush=True)
            pd.DataFrame(rows).to_parquet(f"{out}_runs.parquet", index=False)
    t = df.merge(pd.DataFrame(rows), on=["qid", "cand"], how="left")
    t["ms"] = t["median_ms"].where(~t["timed_out"].fillna(False).astype(bool), args.timeout * 1e3)
    stock = t[t["cand"] == "stock"].set_index("qid")["ms"]
    summary = [{"alpha": "stock", "total_s": stock.sum() / 1e3, "not_stock": 0}]
    for a, p in zip(ALPHAS, picks):
        got = t[t[p]].groupby("qid").head(1).set_index("qid")
        summary.append({"alpha": a, "total_s": got["ms"].sum() / 1e3, "not_stock": int((got["cand"] != "stock").sum()),
                        "faster": int((got["ms"] < stock[got.index] / 1.5).sum()),
                        "slower": int((got["ms"] > stock[got.index] * 1.5).sum())})
    summary = pd.DataFrame(summary)
    summary.to_csv(f"{out}_summary.csv", index=False, float_format="%.3g")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
