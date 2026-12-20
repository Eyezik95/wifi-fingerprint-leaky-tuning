"""Figure: internal estimate vs test error, row-level vs location-grouped, four positioning datasets."""
import json, sys, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt

SUMMARY, PNG = sys.argv[1:3]  # usage: python fig_leakage.py results/summary.json figures/out.png
d = json.load(open(SUMMARY))
rows = d["table"]
BLUE, GREY, DARK, LIGHT = "#2563c9", "#9aa0a6", "#202124", "#dadce0"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#5f6368", "xtick.color": "#5f6368", "ytick.color": "#5f6368", "savefig.dpi": 300, "savefig.bbox": "tight"})
NAMES = {"KNN": "KNN", "RF": "Random Forest", "XGB": "XGBoost", "LGBM": "LightGBM", "MLP": "MLP", "CNNLOC": "CNNLoc"}
TITLES = {"UJI": "UJIIndoorLoc (median 20 fingerprints per location)", "HCXY": "SODIndoorLoc-HCXY (30 per location)",
          "SYL": "SODIndoorLoc-SYL (30 per location)", "TUT": "TUT 2017 (1 per location: no repeats to leak)"}
fig, axes = plt.subplots(2, 2, figsize=(7.2, 7.2), sharex=True)
for ax, ds in zip(axes.flat, ["UJI", "HCXY", "SYL", "TUT"]):
    rs = [r for r in rows if r["ds"] == ds]
    order = ["KNN", "RF", "XGB", "LGBM", "MLP", "CNNLOC"]
    rs = sorted(rs, key=lambda r: order.index(r["model"]))
    yt, yl = [], []
    for i, r in enumerate(rs):
        base = (len(rs) - 1 - i) * 2.2
        for y, a, b, c in [(base + 0.45, r["row_int"], r["row_test"], BLUE), (base - 0.45, r["grp_int"], r["grp_test"], GREY)]:
            ax.plot([a, b], [y, y], color=c, lw=1.6, zorder=2)
            ax.scatter([a], [y], s=22, facecolor="white", edgecolor=c, lw=1.3, zorder=3)
            ax.scatter([b], [y], s=22, color=c, zorder=3)
        yt.append(base); yl.append(NAMES[r["model"]])
    ax.set_yticks(yt); ax.set_yticklabels(yl)
    ax.set_xscale("log"); ax.set_xlim(0.005, 60)
    ax.set_xticks([0.01, 0.1, 1, 10]); ax.set_xticklabels(["0.01", "0.1", "1", "10"])
    ax.xaxis.grid(True, color=LIGHT, lw=0.6, zorder=0); ax.set_axisbelow(True)
    ax.set_title(TITLES[ds], fontsize=8.5, loc="left", color=DARK)
for ax in axes[1]: ax.set_xlabel("Mean 2-D error (m, log scale)")
h1 = plt.Line2D([], [], color=BLUE, marker="o", lw=1.6, label="Row-level split")
h2 = plt.Line2D([], [], color=GREY, marker="o", lw=1.6, label="Location-grouped split")
h3 = plt.Line2D([], [], color=DARK, marker="o", markerfacecolor="white", lw=0, label="Internal estimate")
h4 = plt.Line2D([], [], color=DARK, marker="o", lw=0, label="Test error")
fig.legend(handles=[h1, h2, h3, h4], loc="upper center", bbox_to_anchor=(0.5, 1.0), frameon=False, ncol=4, fontsize=8)
fig.tight_layout(rect=(0, 0, 1, 0.96))
fig.savefig(PNG); print("ok")
