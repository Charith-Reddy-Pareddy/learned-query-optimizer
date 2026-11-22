"""Pad the MSCN sets of each sub-plan into fixed-size arrays, with a mask per set.

Three sets per sub-plan, each padded to the longest in the workload (at least 1):
  tables  table id and its packed sample bitmap (125 bytes, unpacked by the model)
  joins   join edge id
  preds   column id, operator id and scaled value
mask is 1 for a real element and 0 for padding, so an empty set pools to zeros.

  python scripts/mscn_data.py stats_ceb
"""
import argparse

import numpy as np

from gbdt_data import SPLITS, labeled
from run_queries import WORKLOADS


def pad(lists, dtype):
    """(n, width) array of the lists padded with zeros, and its mask."""
    width = max(1, max(len(x) for x in lists))
    out = np.zeros((len(lists), width), dtype=dtype)
    mask = np.zeros((len(lists), width), dtype=np.float32)
    for i, x in enumerate(lists):
        out[i, :len(x)] = x
        mask[i, :len(x)] = 1
    return out, mask


def load(workload):
    """(rows, sets, y, dropped, sizes); sets maps a name to an array, sizes are vocab sizes."""
    feats, vocab, rows, y, dropped = labeled(workload)
    tab, tab_mask = pad(list(feats["tables"]), np.int64)
    bits = np.zeros(tab.shape + (125,), dtype=np.uint8)
    for i, bs in enumerate(feats["bitmaps"]):
        for k, b in enumerate(bs):
            bits[i, k] = np.frombuffer(b, np.uint8)
    join, join_mask = pad(list(feats["joins"]), np.int64)
    col, pred_mask = pad(list(feats["pred_cols"]), np.int64)
    op, _ = pad(list(feats["pred_ops"]), np.int64)
    val, _ = pad(list(feats["pred_vals"]), np.float32)
    sets = {"tab": tab, "bits": bits, "tab_mask": tab_mask, "join": join, "join_mask": join_mask,
            "col": col, "op": op, "val": val, "pred_mask": pred_mask}
    sizes = {"tables": len(vocab["tables"]), "joins": len(vocab["joins"]),
             "cols": max(1, len(vocab["pred_cols"])), "ops": len(vocab["ops"])}
    return rows, sets, y, dropped, sizes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("workload", choices=WORKLOADS)
    args = ap.parse_args()
    rows, sets, y, dropped, sizes = load(args.workload)
    print(f"{args.workload}: {len(rows)} sub-plans, {dropped} dropped without a count, {sizes}")
    for k, v in sets.items():
        print(f"  {k:9s} {v.shape} {v.dtype}")
    for s in SPLITS:
        print(f"  {s}:", rows[s].value_counts().to_dict())


if __name__ == "__main__":
    main()
