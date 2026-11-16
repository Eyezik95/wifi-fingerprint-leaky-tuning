"""Builds the manuscript tables from results/positioning.
usage: python summarize.py DATA_ROOT RESULTS_DIR OUT_JSON
Summaries for the revised manuscript. UJIIndoorLoc RF/XGB/LGBM numbers come from the original run
(same protocol; their per-point predictions were not retained), all else from res/*.json and .npy files."""
import json, sys, numpy as np, pandas as pd
from scipy.stats import wilcoxon

import os
DATA, R, OUT = sys.argv[1:4]  # data root, results/positioning dir, output summary.json
HERE = os.path.dirname(os.path.abspath(__file__))
M = ["KNN", "RF", "XGB", "LGBM", "MLP"]
D = ["UJI", "TUT", "HCXY", "SYL"]
OLD_UJI = {  # original run (manuscript Tables 4-5)
    "RF": dict(default=13.21, row=(3.71, 10.92), grouped=(8.72, 10.49, 0.03, 7.58, 22.10)),
    "LGBM": dict(default=16.71, row=(4.49, 12.33), grouped=(8.92, 11.65, 0.10, 8.55, 24.40)),
    "XGB": dict(default=19.80, row=(5.59, 15.79), grouped=(10.94, 17.15, 0.31, 11.70, 36.63)),
}
OLD_W = {"RF": 1.9e-14, "LGBM": 2.5e-25, "XGB": 1.4e-58}


def ytest(ds):
    import importlib.util
    spec = importlib.util.spec_from_file_location("positioning", f"{HERE}/positioning.py")
    import tempfile; sys.argv = ["positioning", DATA, os.path.join(tempfile.gettempdir(), "pos_tmp"), ds, "KNN"]
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m.load(ds)[3]


rows = []
for ds in D:
    for m in M:
        if ds == "UJI" and m in OLD_UJI:
            o = OLD_UJI[m]
            rows.append(dict(ds=ds, model=m, default=o["default"], row_int=o["row"][0], row_test=o["row"][1],
                             grp_int=o["grouped"][0], grp_test=o["grouped"][1], grp_sd=o["grouped"][2],
                             grp_median=o["grouped"][3], grp_p90=o["grouped"][4]))
            continue
        try:
            r = json.load(open(f"{R}/{ds}_{m}.json"))
        except FileNotFoundError:
            continue
        if "test" not in r.get("grouped_tuned", {}): continue
        g = r["grouped_tuned"]["test"]
        rows.append(dict(ds=ds, model=m, default=r["default"]["test"]["mean"][0], row_int=r["row_tuned"]["internal"],
                         row_test=r["row_tuned"]["test"]["mean"][0], grp_int=r["grouped_tuned"]["internal"],
                         grp_test=g["mean"][0], grp_sd=g["mean"][1], grp_median=g["median"][0], grp_p90=g["p90"][0]))
T = pd.DataFrame(rows)
pd.set_option("display.width", 200)
print(T.round(3).to_string())

print("\n=== selection by lowest internal error ===")
sel = {}
for ds in D:
    t = T[T.ds == ds]
    best_test = t[["row_test", "grp_test"]].min().min()
    out = {}
    for split, ic, tc in [("row", "row_int", "row_test"), ("grouped", "grp_int", "grp_test")]:
        ch = t.loc[t[ic].idxmin()]
        oracle = t.loc[t[tc].idxmin()]
        out[split] = dict(chosen=ch.model, chosen_internal=float(ch[ic]), chosen_test=float(ch[tc]),
                          best_in_split=oracle.model, best_in_split_test=float(oracle[tc]),
                          regret=float(ch[tc] - oracle[tc]), ratio_range=[float((t[tc] / t[ic]).min()), float((t[tc] / t[ic]).max())])
    sel[ds] = out
    print(ds, json.dumps(out, indent=0))

print("\n=== Wilcoxon: best grouped-tuned model vs others (seed-averaged per-point errors) ===")
W = {}
for ds in D:
    y = ytest(ds); errs = {}
    for m in M:
        try:
            P = np.load(f"{R}/{ds}_{m}_grouped_tuned.npy"); errs[m] = np.sqrt(((y - P) ** 2).sum(1))
        except FileNotFoundError:
            pass
    t = T[T.ds == ds]; best = t.loc[t.grp_test.idxmin()].model
    W[ds] = {"best": best}
    if best in errs:
        for m, e in errs.items():
            if m != best:
                W[ds][m] = dict(p=float(wilcoxon(errs[best], e).pvalue), best_lower_share=float(np.mean(errs[best] < e)))
    if ds == "UJI":
        W[ds].update({k: dict(p=v, best_lower_share=None, source="original run") for k, v in OLD_W.items()})
    print(ds, W[ds])
json.dump(dict(table=rows, selection=sel, wilcoxon=W), open(OUT, "w"), indent=1, default=float)
