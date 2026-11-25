"""One self-contained HTML page with the results so far, laid out like a short report.

Reads the committed result files (Q-error tables, uncertainty scores, the vanilla
baseline and the sub-plan counts), draws the figures with matplotlib and embeds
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
METHODS = {"quantile": "Quantile LightGBM", "ensemble": "MSCN ensemble"}
# learned models in distinct hues, Postgres (the baseline) in grey
COLORS = {"lightgbm": "#3b6ea8", "xgboost": "#5f9e6e", "mscn": "#b5534f", "postgres": "#9a9a9a",
          "quantile": "#3b6ea8", "ensemble": "#b5534f"}
PAPER = "#fbfaf7"  # page background, also behind the figures
BASELINE = {"job": "20261104-1807-warm3/job.parquet", "stats_ceb": "20261104-1959-warm3/stats_ceb.parquet"}

plt.rcParams.update({"font.family": "serif", "font.serif": ["Charter", "Georgia", "DejaVu Serif"],
                     "font.size": 9, "axes.edgecolor": "#444", "axes.linewidth": 0.6,
                     "xtick.color": "#333", "ytick.color": "#333", "xtick.major.size": 0})


def short(v):
    """1.36M, 121k, 9.97k, 580, 2.23"""
    return f"{v / 1e6:.3g}M" if v >= 1e6 else f"{v / 1e3:.3g}k" if v >= 1e3 else f"{v:.3g}"


def png(fig, alt):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=160, bbox_inches="tight", facecolor=PAPER)
    plt.close(fig)
    return f'<img alt="{alt}" src="data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}">'


def bars(ax, df, key, names, val, log=False, target=None):
    """Grouped bars: splits on x, one bar per model or method, value printed above each."""
    x, w = np.arange(len(SPLITS)), 0.78 / len(names)
    for i, k in enumerate(names):
        v = [df[(df["split"] == s) & (df[key] == k)][val].iloc[0] for s in SPLITS]
        b = ax.bar(x + (i - (len(names) - 1) / 2) * w, v, w * 0.9, label=names[k], color=COLORS[k])
        ax.bar_label(b, labels=[short(x) for x in v], fontsize=6.5, padding=1.5, color="#444")
    ax.set_xticks(x, SPLITS.values())
    if log:  # Q-error starts at 1; ticks at 1, 2, 5, 10 on short ranges, powers of 10 on long ones
        ax.set_yscale("log")
        ax.set_ylim(bottom=1)
        wide = ax.get_ylim()[1] > 1e3
        ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(subs=(1,) if wide else (1, 2, 5)))
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: short(v)))
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    if target is not None:  # coverage: the whole 0-1 range, so labels clear the target line
        ax.set_ylim(0, 1)
        ax.axhline(target, color="#222", ls=(0, (4, 3)), lw=0.8)
    if not log:
        ax.axhline(0, color="#444", lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6", lw=0.6)
    ax.set_axisbelow(True)
    ax.set_facecolor(PAPER)


def figure(data, key, names, val, alt, **kw):
    """The two benchmarks side by side with one legend; the caption is written in the page."""
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 2.9))
    for ax, (w, df) in zip(axes, data.items()):
        bars(ax, df, key, names, val, **kw)
        ax.set_title(SETS[w], fontsize=9.5, loc="left")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=len(names),
               frameon=False, bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout(w_pad=3)
    return png(fig, alt)


def table(df, cols):
    """df with columns renamed by cols ({column: header}); text left, numbers right."""
    df = df[list(cols)].rename(columns=cols)
    num = [pd.api.types.is_numeric_dtype(df[c]) for c in df.columns]
    head = "".join(f"<th class=n>{c}</th>" if n else f"<th>{c}</th>" for c, n in zip(df.columns, num))
    rows = []
    for r in df.itertuples(index=False):
        cells = [f"<td class=n>{short(v)}</td>" if isinstance(v, float) else
                 f"<td class=n>{v:,}</td>" if isinstance(v, (int, np.integer)) else f"<td>{v}</td>" for v in r]
        rows.append("<tr>" + "".join(cells) + "</tr>")
    return f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(rows)}</tbody></table>"


class Doc:
    """Numbers figures and tables as they are added."""
    def __init__(self):
        self.parts, self.fig, self.tab = [], 0, 0

    def add(self, *html):
        self.parts += html

    def figure(self, img, caption):
        self.fig += 1
        self.add(f"<figure>{img}<figcaption><b>Figure {self.fig}.</b> {caption}</figcaption></figure>")

    def table(self, html, caption):
        self.tab += 1
        self.add(f"<figure class=t><figcaption><b>Table {self.tab}.</b> {caption}</figcaption>{html}</figure>")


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
        data.append({"set": SETS[w], "queries": len(b), "runtime": round(b.median_ms.sum() / 1000, 1),
                     "subplans": len(s), "distinct": s.sql.nunique(), "counted": int(c["count"].notna().sum()),
                     "timeouts": int(c["count"].isna().sum())})

    named = lambda d, names, key: pd.concat([df.assign(set=SETS[w]) for w, df in d.items()]) \
        .replace({"split": SPLITS, key: names})
    med = q["job"].set_index(["split", "model"])["median"]
    worst = q["job"].set_index(["split", "model"])["max"]["random", "mscn"]

    d = Doc()
    d.add("<header><h1>Learned Query Optimizer</h1>",
          "<p class=meta>Results so far on JOB and STATS-CEB &middot; PostgreSQL 13.1</p></header>",
          "<p class=abstract>We train row-count estimators for the sub-plans PostgreSQL sizes while planning, "
          "and give each estimate an interval that says how unsure it is. On JOB, the median Q-error on the random "
          f"split falls from {short(med['random', 'postgres'])} with Postgres's own estimates to "
          f"{short(med['random', 'lightgbm'])} with LightGBM. On STATS-CEB, Postgres is already close, and on joins "
          "larger than any seen in training it is the best of the four. The intervals start out too narrow; "
          "calibrating them on the validation queries brings coverage close to the 80% target, but on JOB their width "
          "still says little about which estimates are wrong. No query has yet run with learned estimates.</p>")

    d.add("<h2>1&ensp;Data</h2>",
          "<p>Each benchmark query is planned on stock Postgres, every sub-plan the planner sizes is recorded, and "
          "its true row count is taken with <code>COUNT(*)</code>. Splits are by query, so no query is on both sides: "
          "<i>random</i> shuffles queries, <i>held-out templates</i> tests on join graphs never seen in training, and "
          "<i>bigger joins</i> trains on small joins and tests on larger ones.</p>")
    d.table(table(pd.DataFrame(data), {"set": "Benchmark", "queries": "Queries", "runtime": "Runtime (s)",
                                       "subplans": "Sub-plans", "distinct": "Distinct", "counted": "Counted",
                                       "timeouts": "Timed out"}),
            "Benchmarks and training data. Runtime is the sum of per-query medians on stock Postgres (3 warm-ups, "
            "3 timed runs). Sub-plans whose count timed out after a 5-minute retry have no label and are left out.")

    d.add("<h2>2&ensp;Estimation error</h2>",
          "<p>Q-error is max(estimate/true, true/estimate) with both clamped to at least 1, so 1 is exact and 10 means "
          "ten times off in either direction. All figures are on the test sub-plans of each split.</p>")
    d.figure(figure(q, "model", MODELS, "median", "Median Q-error by split", log=True),
             "Median Q-error by split, log scale. Lower is better.")
    d.figure(figure(q, "model", MODELS, "p99", "99th-percentile Q-error by split", log=True),
             "99th-percentile Q-error. A plan usually goes wrong on one large misestimate, so the tail matters "
             "more than the median.")
    d.table(table(named(q, MODELS, "model"), {"set": "Benchmark", "split": "Split", "model": "Model",
                                              "n": "Sub-plans", "median": "Median", "p90": "90th",
                                              "p99": "99th", "max": "Max"}),
            "Q-error on the test sub-plans.")

    d.add("<h2>3&ensp;Uncertainty</h2>",
          "<p>Two kinds of interval, each meant to hold 80% of true counts: quantile LightGBM gives the 10th and "
          "90th percentile, and five MSCN models trained with different seeds give mean &plusmn; 1.28 standard "
          "deviations. <i>Coverage</i> is the share of true counts inside. <i>Rank correlation</i> (Spearman, width "
          "against Q-error) asks whether a model is least sure where it is most wrong, which is what an "
          "uncertainty-aware plan choice needs.</p>")
    d.figure(figure(u, "method", METHODS, "coverage", "Coverage of the 80% interval", target=0.8),
             "Coverage of the raw intervals. The dashed line is the 80% target.")
    if cal:
        d.figure(figure(cal, "method", METHODS, "coverage", "Coverage after calibration", target=0.8),
                 "Coverage after split-conformal calibration on the validation queries: each interval is widened "
                 "by the amount that would have held 80% of validation counts.")
    d.figure(figure(u, "method", METHODS, "spearman", "Rank correlation of width with Q-error"),
             "Rank correlation between interval width and Q-error. Calibration widens every interval in a split "
             "by the same rule, so it leaves this unchanged.")
    ucols = {"set": "Benchmark", "split": "Split", "method": "Method", "n": "Sub-plans",
             "coverage": "Coverage", "width": "Width (log)", "spearman": "Rank corr."}
    d.table(table(named(u, METHODS, "method"), ucols), "Raw intervals on the test sub-plans.")
    if cal:
        d.table(table(named(cal, METHODS, "method"), {**ucols, "k": "k"}),
                "Calibrated intervals. k is the widening: added to both ends for the quantile model, a multiple of "
                "the standard deviation for the ensemble.")

    d.add("<h2>4&ensp;Caveats</h2><ul>",
          "<li>These are estimate accuracies only; the runtime effect needs the learned estimates in the planner.</li>",
          "<li>The JOB random split is uneven: a few heavy queries dominate its test side.</li>",
          "<li>The validation queries also decided when training stopped, so calibration on them is slightly "
          "optimistic.</li>",
          f"<li>No hyperparameters have been tuned. One MSCN estimate on JOB random is off by {short(worst)} times.</li>",
          "</ul>")

    style = """
body{margin:0;background:#fbfaf7;color:#1d1d1b;font:16px/1.6 Charter,"Bitstream Charter",Georgia,serif}
main{max-width:860px;margin:0 auto;padding:48px 20px 72px}
header{border-bottom:1px solid #1d1d1b;padding-bottom:14px;margin-bottom:22px}
h1{font-size:30px;font-weight:normal;margin:0;letter-spacing:.01em}
h2{font-size:19px;font-weight:normal;margin:40px 0 8px}
.meta{margin:6px 0 0;font:13px/1.4 -apple-system,"Helvetica Neue",sans-serif;color:#6b6a65}
.abstract{font-size:15.5px;margin:0 0 8px}
p{margin:8px 0}
code{font-size:14px}
figure{margin:22px 0}
figure img{width:100%;display:block}
figcaption{font-size:14px;color:#3d3c38;margin-top:6px}
figure.t figcaption{margin:0 0 6px}
.t{overflow-x:auto}
table{border-collapse:collapse;font:13px/1.35 -apple-system,"Helvetica Neue",sans-serif;font-variant-numeric:tabular-nums;
  border-top:1.5px solid #1d1d1b;border-bottom:1.5px solid #1d1d1b;min-width:100%}
thead th{border-bottom:1px solid #1d1d1b;font-weight:600;text-align:left;padding:6px 10px}
td{padding:4px 10px;white-space:nowrap}
td.n,th.n{text-align:right}
thead th{white-space:nowrap}
ul{padding-left:20px}
li{margin:4px 0}
"""
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("<!doctype html><html lang=en><meta charset=utf-8>"
                        "<meta name=viewport content=\"width=device-width,initial-scale=1\">"
                        f"<title>Learned Query Optimizer</title><style>{style}</style>\n<main>\n"
                        + "\n".join(d.parts) + "\n</main>\n")
    print(args.out)


if __name__ == "__main__":
    main()
