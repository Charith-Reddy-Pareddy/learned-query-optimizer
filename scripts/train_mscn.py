"""Train MSCN on log counts, one model per split, and keep test predictions.

Adam on mean squared error of log counts. After each epoch the val loss is checked;
training stops when it has not improved for --patience epochs and the best state
is kept. Predictions are log counts, in the same format as train_gbdt.py.
Other --seed values write {workload}_s{seed}.parquet, so several seeds form an ensemble.
The val rows' predictions go to the same name with _val, for calibrate.py.

  python scripts/train_mscn.py stats_ceb
"""
import argparse
import copy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from gbdt_data import SPLITS
from mscn import MSCN, batch
from mscn_data import load
from run_queries import ROOT, WORKLOADS


def predict(model, sets, idx, device, bs):
    model.eval()
    with torch.no_grad():
        return torch.cat([model(batch(sets, idx[i:i + bs], device)).cpu()
                          for i in range(0, len(idx), bs)]).numpy()


def fit(sets, y, sizes, tr, va, args, device):
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    model = MSCN(sizes).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    best, best_state, wait = np.inf, None, 0
    for epoch in range(args.epochs):
        model.train()
        order = rng.permutation(tr)
        for i in range(0, len(order), args.batch):
            idx = order[i:i + args.batch]
            target = torch.from_numpy(y[idx]).float().to(device)
            loss = F.mse_loss(model(batch(sets, idx, device)), target)
            opt.zero_grad()
            loss.backward()
            opt.step()
        val = np.mean((predict(model, sets, va, device, args.batch) - y[va]) ** 2)
        if val < best:
            best, best_state, wait = val, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= args.patience:
                break
    model.load_state_dict(best_state)
    return model, epoch + 1, best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("workload", choices=WORKLOADS)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    rows, sets, y, dropped, sizes = load(args.workload)
    print(f"{args.workload}: {len(rows)} sub-plans ({dropped} dropped without a count), {device}")
    out, vals = [], []
    for split in SPLITS:
        side = rows[split].to_numpy()
        tr, va, te = (np.flatnonzero(side == s) for s in ("train", "val", "test"))
        model, epochs, val = fit(sets, y, sizes, tr, va, args, device)
        pred = predict(model, sets, te, device, args.batch)
        rmse = np.sqrt(np.mean((pred - y[te]) ** 2))
        print(f"  {split:11s} {epochs:4d} epochs, val mse {val:.3f}, test rmse {rmse:.3f} (log)",
              flush=True)
        out.append(rows.loc[te, ["qid", "kind", "pos", "count"]]
                   .assign(split=split, model="mscn", pred=pred))
        vals.append(rows.loc[va, ["qid", "kind", "pos", "count"]]
                    .assign(split=split, model="mscn", pred=predict(model, sets, va, device, args.batch)))

    name = args.workload if args.seed == 7 else f"{args.workload}_s{args.seed}"
    path = args.out or ROOT / "results/mscn" / f"{name}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(out, ignore_index=True).to_parquet(path, index=False)
    pd.concat(vals, ignore_index=True).to_parquet(path.with_name(path.stem + "_val.parquet"), index=False)
    print(path)


if __name__ == "__main__":
    main()
