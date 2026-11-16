"""Figure: internal estimate vs test error, row-level vs location-grouped, four positioning datasets."""
import json, sys, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt

SUMMARY, PNG = sys.argv[1:3]  # usage: python fig_leakage.py results/summary.json figures/out.png
d = json.load(open(SUMMARY))
rows = d["table"]
BLUE, GREY, DARK, LIGHT = "#2563c9", "#9aa0a6", "#202124", "#dadce0"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#5f6368", "xtick.color": "#5f6368", "ytick.color": "#5f6368", "savefig.dpi": 300, "savefig.bbox": "tight"})
NAMES = {"KNN": "KNN", "RF": "Random Forest", "XGB": "XGBoost", "LGBM": "LightGBM", "MLP": "MLP"}
TITLES = {"UJI": "UJIIndoorLoc (median 20 fingerprints per location)", "HCXY": "SODIndoorLoc-HCXY (30 per location)",
          "SYL": "SODIndoorLoc-SYL (30 per location)", "TUT": "TUT 2017 (1 per location: no repeats to leak)"}
fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.4), sharex=True)
for ax, ds in zip(axes.flat, ["UJI", "HCXY", "SYL", "TUT"]):
    rs = [r for r in rows if r["ds"] == ds]
    order = ["KNN", "RF", "XGB", "LGBM", "MLP"]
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
    ax.set_xscale("log"); ax.set_xlim(0.005, 40)
    ax.set_xticks([0.01, 0.1, 1, 10]); ax.set_xticklabels(["0.01", "0.1", "1", "10"])
    ax.xaxis.grid(True, color=LIGHT, lw=0.6, zorder=0); ax.set_axisbelow(True)
    ax.set_title(TITLES[ds], fontsize=8.5, loc="left", color=DARK)
for ax in axes[1]: ax.set_xlabel("Mean 2-D error (m, log scale)")
h1 = plt.Line2D([], [], color=BLUE, marker="o", lw=1.6, label="Row-level split")
h2 = plt.Line2D([], [], color=GREY, marker="o", lw=1.6, label="Location-grouped split")
fig.legend(handles=[h1, h2], loc="upper right", bbox_to_anchor=(0.99, 0.965), frameon=False, ncol=2, fontsize=8)
fig.suptitle("Row-level tuning promises far lower error than the test set delivers wherever fingerprints repeat",
             x=0.01, ha="left", fontsize=10, fontweight="bold", color=DARK)
fig.text(0.01, -0.01, "Open circle = internal validation estimate; filled = held-out test error (tree and MLP test errors are five-seed means).",
         fontsize=7.5, color="#5f6368")
fig.tight_layout(rect=(0, 0, 1, 0.93))
fig.savefig(PNG); print("ok")
