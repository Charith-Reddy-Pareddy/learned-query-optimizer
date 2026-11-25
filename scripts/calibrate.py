"""Calibrate the uncertainty intervals on the val queries (split conformal), then score them on test.

For each split, a score per val sub-plan says how far its true log count y fell
outside the interval:
  quantile  s = max(q10 - y, y - q90), and test gets [q10 - k, q90 + k]
  ensemble  s = |y - mean| / std,      and test gets mean +/- k * std
k is the 80% conformal quantile of the val scores, so about 80% of test counts land
inside if test looks like val. Adding or scaling by one k per split keeps the order
of the widths, so the rank correlation with Q-error stays the same; only coverage moves.

Val was also used for early stopping, so it is not fully held out.

  python scripts/calibrate.py stats_ceb
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from run_queries import ROOT, WORKLOADS
from uncertainty import ensemble, score

LEVEL = 0.8


def conformal(s, level=LEVEL):
    """The ceil((n+1) level)/n quantile of the scores, the usual finite-sample choice."""
    n = len(s)
    return np.quantile(s, min(1.0, np.ceil((n + 1) * level) / n), method="higher")


def logcount(df):
    return np.log(np.maximum(df["count"].to_numpy(dtype=float), 1.0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("workload", choices=WORKLOADS)
    ap.add_argument("--seeds", type=int, nargs="+", default=[7, 8, 9, 10, 11])
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    res = ROOT / "results"
    qt = pd.read_parquet(res / "quantile" / f"{args.workload}.parquet")
    qv = pd.read_parquet(res / "quantile" / f"{args.workload}_val.parquet")
    et = ensemble(res, args.workload, args.seeds)
    ev = ensemble(res, args.workload, args.seeds, "_val")
    et["std"] = np.maximum((et["hi"] - et["mean"]) / 1.28, 1e-6)
    ev["std"] = np.maximum((ev["hi"] - ev["mean"]) / 1.28, 1e-6)

    rows, ks = [], []
    for split in qt["split"].unique():
        v, t = qv[qv["split"] == split], qt[qt["split"] == split].copy()
        k = conformal(np.maximum(v["q10"] - logcount(v), logcount(v) - v["q90"]))
        rows += score(t.assign(lo=t["q10"] - k, hi=t["q90"] + k), "quantile", "lo", "hi", "q50")
        ks.append(k)
        v, t = ev[ev["split"] == split], et[et["split"] == split].copy()
        k = conformal(np.abs(logcount(v) - v["mean"]) / v["std"])
        rows += score(t.assign(lo=t["mean"] - k * t["std"], hi=t["mean"] + k * t["std"]),
                      "ensemble", "lo", "hi", "mean")
        ks.append(k)
    table = pd.DataFrame(rows).assign(k=ks)
    out = args.out or res / "uncertainty" / f"{args.workload}_calibrated.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False, float_format="%.3g")
    print(table.to_string(index=False, float_format=lambda x: f"{x:.3g}"))


if __name__ == "__main__":
    main()
