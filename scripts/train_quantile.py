"""LightGBM quantile models: a low, middle and high log count per sub-plan.

One model per split and quantile (--qs, default 0.1 0.5 0.9), with the parameters
of train_gbdt.py and the pinball loss instead of squared error. The gap between
the high and low quantile is how unsure the estimate is: an 80% interval by default.
The val rows' predictions go to {workload}_val.parquet, for calibrate.py.

  python scripts/train_quantile.py stats_ceb
"""
import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from gbdt_data import SPLITS, load
from run_queries import ROOT, WORKLOADS
from train_gbdt import LGB


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("workload", choices=WORKLOADS)
    ap.add_argument("--qs", type=float, nargs="+", default=[0.1, 0.5, 0.9])
    ap.add_argument("--rounds", type=int, default=3000)
    ap.add_argument("--patience", type=int, default=100)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    rows, X, y, dropped = load(args.workload)
    X = X.to_numpy()
    print(f"{args.workload}: {len(rows)} sub-plans ({dropped} dropped without a count)")
    out, vals = [], []
    for split in SPLITS:
        side = rows[split].to_numpy()
        tr, va, te = side == "train", side == "val", side == "test"
        part = rows.loc[te, ["qid", "kind", "pos", "count"]].assign(split=split)
        vpart = rows.loc[va, ["qid", "kind", "pos", "count"]].assign(split=split)
        for q in args.qs:
            params = dict(LGB, objective="quantile", alpha=q)
            m = lgb.train(params, lgb.Dataset(X[tr], y[tr]), args.rounds,
                          valid_sets=[lgb.Dataset(X[va], y[va])],
                          callbacks=[lgb.early_stopping(args.patience, verbose=False)])
            part[f"q{round(q * 100)}"] = m.predict(X[te], num_iteration=m.best_iteration)
            vpart[f"q{round(q * 100)}"] = m.predict(X[va], num_iteration=m.best_iteration)
            below = np.mean(y[te] <= part[f"q{round(q * 100)}"].to_numpy())
            print(f"  {split:11s} q={q:.2f} {m.best_iteration:5d} rounds, "
                  f"{below:.2f} of test at or below", flush=True)
        out.append(part)
        vals.append(vpart)

    path = args.out or ROOT / "results/quantile" / f"{args.workload}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(out, ignore_index=True).to_parquet(path, index=False)
    pd.concat(vals, ignore_index=True).to_parquet(path.with_name(path.stem + "_val.parquet"), index=False)
    print(path)


if __name__ == "__main__":
    main()
