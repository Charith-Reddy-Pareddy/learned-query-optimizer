"""Train LightGBM and XGBoost on log counts, one model per split, and keep test predictions.

Each model fits the train side of its split and stops when the val side has not
improved for --patience rounds. Predictions are log counts, like the target.

  python scripts/train_gbdt.py stats_ceb
"""
import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb

from gbdt_data import SPLITS, load
from run_queries import ROOT, WORKLOADS

LGB = {"objective": "regression", "learning_rate": 0.05, "num_leaves": 63,
       "min_data_in_leaf": 5, "seed": 7, "verbosity": -1}
XGB = {"objective": "reg:squarederror", "eta": 0.05, "max_depth": 8,
       "min_child_weight": 5, "seed": 7}


def fit_lgb(X, y, tr, va, rounds, patience):
    m = lgb.train(LGB, lgb.Dataset(X[tr], y[tr]), rounds,
                  valid_sets=[lgb.Dataset(X[va], y[va])],
                  callbacks=[lgb.early_stopping(patience, verbose=False)])
    return lambda Z: m.predict(Z, num_iteration=m.best_iteration), m.best_iteration


def fit_xgb(X, y, tr, va, rounds, patience):
    m = xgb.train(XGB, xgb.DMatrix(X[tr], y[tr]), rounds,
                  evals=[(xgb.DMatrix(X[va], y[va]), "val")],
                  early_stopping_rounds=patience, verbose_eval=False)
    best = m.best_iteration + 1
    return lambda Z: m.predict(xgb.DMatrix(Z), iteration_range=(0, best)), best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("workload", choices=WORKLOADS)
    ap.add_argument("--rounds", type=int, default=3000)
    ap.add_argument("--patience", type=int, default=100)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    rows, X, y, dropped = load(args.workload)
    X = X.to_numpy()
    print(f"{args.workload}: {len(rows)} sub-plans ({dropped} dropped without a count)")
    out = []
    for split in SPLITS:
        side = rows[split].to_numpy()
        tr, va, te = side == "train", side == "val", side == "test"
        for name, fit in [("lightgbm", fit_lgb), ("xgboost", fit_xgb)]:
            predict, best = fit(X, y, tr, va, args.rounds, args.patience)
            pred = predict(X[te])
            rmse = np.sqrt(np.mean((pred - y[te]) ** 2))
            print(f"  {split:11s} {name:8s} {best:5d} rounds, test rmse {rmse:.3f} (log)")
            out.append(rows.loc[te, ["qid", "kind", "pos", "count"]]
                       .assign(split=split, model=name, pred=pred))

    path = args.out or ROOT / "results/gbdt" / f"{args.workload}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(out, ignore_index=True).to_parquet(path, index=False)
    print(path)


if __name__ == "__main__":
    main()
