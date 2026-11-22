"""MSCN (Kipf et al. 2019): a set-based network that predicts the log count of a sub-plan.

Each element of a set becomes one vector:
  table  one-hot table id ++ its 1000 sample bits (1 = the row passes the filters)
  join   one-hot join edge id
  pred   one-hot column ++ one-hot operator ++ scaled value
Each set has its own 2-layer ReLU MLP; the outputs are averaged over the real
elements (the mask), the three averages concatenated, and a 2-layer MLP gives the
log count.

  python scripts/mscn.py stats_ceb   # one forward/backward pass on real batches
"""
import argparse

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from mscn_data import load
from run_queries import WORKLOADS


def mlp(d_in, hid):
    return nn.Sequential(nn.Linear(d_in, hid), nn.ReLU(), nn.Linear(hid, hid), nn.ReLU())


def pool(x, mask):
    """Average of x over the elements where mask is 1 (zeros for an empty set)."""
    m = mask.unsqueeze(-1)
    return (x * m).sum(1) / m.sum(1).clamp(min=1)


class MSCN(nn.Module):
    def __init__(self, sizes, hid=256):
        super().__init__()
        self.sizes = sizes
        self.tab = mlp(sizes["tables"] + 1000, hid)
        self.join = mlp(sizes["joins"], hid)
        self.pred = mlp(sizes["cols"] + sizes["ops"] + 1, hid)
        self.out = nn.Sequential(nn.Linear(3 * hid, hid), nn.ReLU(), nn.Linear(hid, 1))

    def forward(self, b):
        s = self.sizes
        bits = torch.stack([(b["bits"] >> (7 - k)) & 1 for k in range(8)], -1)  # msb first
        tab = torch.cat([F.one_hot(b["tab"], s["tables"]).float(),
                         bits.flatten(-2).float()], -1)
        join = F.one_hot(b["join"], s["joins"]).float()
        pred = torch.cat([F.one_hot(b["col"], s["cols"]).float(),
                          F.one_hot(b["op"], s["ops"]).float(), b["val"].unsqueeze(-1)], -1)
        h = torch.cat([pool(self.tab(tab), b["tab_mask"]),
                       pool(self.join(join), b["join_mask"]),
                       pool(self.pred(pred), b["pred_mask"])], -1)
        return self.out(h).squeeze(-1)


def batch(sets, idx, device):
    """The rows idx of every set array, as tensors on device."""
    return {k: torch.from_numpy(v[idx]).to(device) for k, v in sets.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("workload", choices=WORKLOADS)
    args = ap.parse_args()
    rows, sets, y, _, sizes = load(args.workload)
    torch.manual_seed(7)
    model = MSCN(sizes)
    idx = np.arange(min(64, len(rows)))
    pred = model(batch(sets, idx, "cpu"))
    loss = F.mse_loss(pred, torch.from_numpy(y[idx]).float())
    loss.backward()
    grads = sum(p.grad.abs().sum().item() for p in model.parameters())
    n = sum(p.numel() for p in model.parameters())
    print(f"{args.workload}: {n} parameters, batch {len(idx)}, "
          f"loss {loss.item():.3f}, grad sum {grads:.3g}")


if __name__ == "__main__":
    main()
