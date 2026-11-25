"""One self-contained HTML page with the results so far: charts and the numbers behind them.

Reads the committed result files (Q-error tables, uncertainty scores, the vanilla
baseline and the sub-plan counts), draws the charts with matplotlib and embeds
them as PNGs, so the page opens from disk with nothing else.

  python scripts/dashboard.py   # writes results/dashboard/index.html
"""
import argparse
import base64
import io
from pathlib import Path

import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from run_queries import ROOT

RES = ROOT / "results"
SETS = {"job": "JOB", "stats_ceb": "STATS-CEB"}
SPLITS = {"random": "Random", "by_template": "Held-out templates", "by_joins": "Bigger joins"}
MODELS = {"lightgbm": "LightGBM", "xgboost": "XGBoost", "mscn": "MSCN", "postgres": "Postgres"}
METHODS = {"quantile": "Quantile LightGBM", "ensemble": "MSCN ensemble (5 seeds)"}
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
BASELINE = {"job": "20261104-1807-warm3/job.parquet", "stats_ceb": "20261104-1959-warm3/stats_ceb.parquet"}


def short(v):
    """1.36M, 121k, 9.97k, 580, 2.23"""
    return f"{v / 1e6:.3g}M" if v >= 1e6 else f"{v / 1e3:.3g}k" if v >= 1e3 else f"{v:.3g}"


def png(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    return f'<img alt="" src="data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}">'


def bars(ax, df, key, names, val, log=False, target=None):
    """Grouped bars: splits on x, one bar per model or method, value printed on top."""
    x, w = np.arange(len(SPLITS)), 0.8 / len(names)
    for i, (k, name) in enumerate(names.items()):
        v = [df[(df["split"] == s) & (df[key] == k)][val].iloc[0] for s in SPLITS]
        b = ax.bar(x + (i - (len(names) - 1) / 2) * w, v, w * 0.92, label=name, color=COLORS[i])
        ax.bar_label(b, labels=[short(x) for x in v], fontsize=7, padding=2)
    ax.set_xticks(x, SPLITS.values(), fontsize=8)
    if log:  # Q-error starts at 1; ticks at 1, 2, 5, 10 on short ranges, powers of 10 on long ones
        ax.set_yscale("log")
        ax.set_ylim(bottom=1)
        wide = ax.get_ylim()[1] > 1e3
        ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(subs=(1,) if wide else (1, 2, 5)))
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: short(v)))
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    if target is not None:
        ax.axhline(target, color="0.2", ls="--", lw=1)
    ax.axhline(0, color="0.6", lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="0.9")
    ax.set_axisbelow(True)


def figure(data, key, names, val, title, **kw):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    for ax, (w, df) in zip(axes, data.items()):
        bars(ax, df, key, names, val, **kw)
        ax.set_title(SETS[w], fontsize=10)
    axes[0].legend(fontsize=8, frameon=False, ncol=len(names), loc="upper left", bbox_to_anchor=(0, 1.22))
    fig.suptitle(title, fontsize=11, x=0.01, ha="left", y=1.1)
    return png(fig)


def table(df):
    return df.to_html(index=False, border=0, float_format=short)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=RES / "dashboard" / "index.html")
    args = ap.parse_args()

    q = {w: pd.read_csv(RES / "gbdt" / f"{w}_qerror.csv") for w in SETS}
    u = {w: pd.read_csv(RES / "uncertainty" / f"{w}.csv") for w in SETS}
    cal = {w: RES / "uncertainty" / f"{w}_calibrated.csv" for w in SETS}
    cal = {w: pd.read_csv(p) for w, p in cal.items() if p.exists()}

    data = []
    for w in SETS:
        b = pd.read_parquet(RES / "vanilla" / BASELINE[w])
        s = pd.read_parquet(RES / "subplans" / f"{w}.parquet")
        c = pd.read_parquet(RES / "true_counts" / f"{w}.parquet")
        data.append({"benchmark": SETS[w], "queries": len(b), "Postgres runtime (s)": round(b.median_ms.sum() / 1000, 1),
                     "sub-plans": len(s), "distinct": s.sql.nunique(), "true counts": int(c["count"].notna().sum()),
                     "count timed out": int(c["count"].isna().sum())})

    named = lambda d: pd.concat([df.assign(benchmark=SETS[w]) for w, df in d.items()])
    qtab = named(q).replace({"split": SPLITS, "model": MODELS})
    utab = named(u).replace({"split": SPLITS, "method": METHODS})
    job = q["job"].set_index(["split", "model"])["median"]

    parts = [
        "<h1>Learned Query Optimizer: results</h1>",
        "<p>A learned cardinality estimator for PostgreSQL 13.1 that also says how unsure it is, measured on JOB (IMDB) "
        "and STATS-CEB against Postgres's own estimates. Q-error is how many times off a row-count estimate is, "
        "either way; 1 is exact. All numbers are on held-out test sub-plans.</p>",
        f"<p class=key>On JOB, the median Q-error on the random split drops from {job['random', 'postgres']:.3g} (Postgres) "
        f"to {job['random', 'lightgbm']:.3g} (LightGBM). On STATS-CEB Postgres is already close, and it is the best "
        "on bigger joins than training saw.</p>",
        "<h2>Data</h2>", table(pd.DataFrame(data)),
        "<p class=note>Runtime is the sum of per-query medians over 3 timed runs after 3 warm-ups. Sub-plans whose "
        "COUNT(*) timed out after a 5-minute retry have no true count and are left out.</p>",
        "<h2>Estimation error</h2>",
        figure(q, "model", MODELS, "median", "Median Q-error (log scale, lower is better)", log=True),
        figure(q, "model", MODELS, "p99", "99th-percentile Q-error (log scale, lower is better)", log=True),
        "<p class=note>Random shuffles queries, held-out templates tests on join graphs never seen in training, "
        "bigger joins trains on small joins and tests on larger ones.</p>",
        table(qtab[["benchmark", "split", "model", "n", "median", "p90", "p99", "max"]]),
        "<h2>Uncertainty</h2>",
        "<p>Each method gives an interval meant to hold 80% of true counts. Coverage is how often it does; rank "
        "correlation (Spearman, interval width against Q-error) says whether a model is least sure where it is most wrong.</p>",
        figure(u, "method", METHODS, "coverage", "Coverage of the 80% interval (dashed line: target)", target=0.8),
    ]
    if cal:
        parts += [figure(cal, "method", METHODS, "coverage", "Coverage after calibrating on the val queries", target=0.8),
                  table(named(cal).replace({"split": SPLITS, "method": METHODS})
                        [["benchmark", "split", "method", "n", "coverage", "width", "k"]])]
    parts += [
        figure(u, "method", METHODS, "spearman", "Rank correlation of interval width with Q-error (higher is better)"),
        table(utab[["benchmark", "split", "method", "n", "coverage", "width", "median_q", "spearman"]]),
        "<h2>Caveats</h2><ul>",
        "<li>These are estimate accuracies only: no query has run with learned estimates yet.</li>",
        "<li>On JOB the random split's test side is dominated by a few heavy queries.</li>",
        f"<li>No hyperparameter tuning yet. One MSCN estimate on JOB random is off by "
        f"{short(q['job'].set_index(['split', 'model'])['max']['random', 'mscn'])} times.</li>",
        "</ul>",
    ]
    style = ("body{font:15px/1.55 system-ui,sans-serif;max-width:1000px;margin:32px auto;padding:0 16px;color:#17191c}"
             "h1{font-size:28px}h2{margin-top:36px}img{max-width:100%;margin:12px 0}.key{font-size:17px}"
             ".note{color:#5a5e66;font-size:13px}table{border-collapse:collapse;font-size:13px;margin:8px 0;"
             "font-variant-numeric:tabular-nums}th,td{padding:4px 10px;border-bottom:1px solid #e3e4e6;text-align:right}"
             "th{color:#5a5e66}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(f"<!doctype html><meta charset=utf-8><title>Learned Query Optimizer: results</title>"
                        f"<style>{style}</style>\n" + "\n".join(parts) + "\n")
    print(args.out)


if __name__ == "__main__":
    main()
