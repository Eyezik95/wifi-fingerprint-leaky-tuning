"""Figure: cumulative distribution of 2-D test errors after location-grouped tuning, one panel per dataset.

usage: python fig_cdf.py DATA_ROOT RESULTS_DIR OUT_PNG
"""
import os, sys, tempfile, importlib.util
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt

DATA, R, OUT = sys.argv[1:4]
HERE = os.path.dirname(os.path.abspath(__file__))


def ytest(ds):
    spec = importlib.util.spec_from_file_location("positioning", f"{HERE}/positioning.py")
    sys.argv = ["positioning", DATA, os.path.join(tempfile.gettempdir(), "pos_tmp"), ds, "KNN"]
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m.load(ds)[3]


MODELS = [("KNN", "KNN", "#2a78d6", "-"), ("RF", "Random Forest", "#eb6834", "-"), ("XGB", "XGBoost", "#1baf7a", "--"),
          ("LGBM", "LightGBM", "#eda100", "-."), ("MLP", "MLP", "#e87ba4", ":"), ("CNNLOC", "CNNLoc", "#6b5bd2", (0, (5, 1, 1, 1)))]
TITLES = {"UJI": "UJIIndoorLoc", "HCXY": "SODIndoorLoc-HCXY", "SYL": "SODIndoorLoc-SYL", "TUT": "TUT 2017"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#5f6368", "xtick.color": "#5f6368", "ytick.color": "#5f6368", "savefig.dpi": 300, "savefig.bbox": "tight"})
fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.8))
for ax, ds in zip(axes.flat, ["UJI", "HCXY", "SYL", "TUT"]):
    y = ytest(ds); hi = 0
    for key, name, col, ls in MODELS:
        f = f"{R}/{ds}_{key}_grouped_tuned.npy"
        if not os.path.exists(f): continue
        e = np.sort(np.sqrt(((y - np.load(f)) ** 2).sum(1)))
        ax.plot(e, np.arange(1, len(e) + 1) / len(e), color=col, ls=ls, lw=2, label=name)
        if key in ("KNN", "RF", "XGB", "LGBM"): hi = max(hi, np.percentile(e, 98))
    ax.set_xlim(0, hi); ax.set_ylim(0, 1)
    ax.yaxis.grid(True, color="#dadce0", lw=0.6); ax.set_axisbelow(True)
    ax.set_title(TITLES[ds], fontsize=8.5, loc="left", color="#202124")
for ax in axes[1]: ax.set_xlabel("2-D error (m)")
for ax in axes[:, 0]: ax.set_ylabel("Share of test points")
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=6, frameon=False, fontsize=8)
fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.savefig(OUT); print("ok")
