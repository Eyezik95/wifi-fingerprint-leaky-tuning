"""UCI Wireless Indoor Localization: room classification with nested cross-validation.

usage: python uci.py DATA_ROOT OUT_JSON
Outer: stratified 5-fold repeated 5 times (25 folds). Inner: stratified 3-fold grid search on the outer training fold.
Reports accuracy and macro-F1 for library defaults and tuned models, plus a paired Wilcoxon test against KNN.
"""
import sys, json, warnings
import numpy as np
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, f1_score
from scipy.stats import wilcoxon
import xgboost as xgb, lightgbm as lgb

warnings.filterwarnings("ignore")
ROOT, OUT = sys.argv[1:3]
NJ = 2


def clf(name, p, seed):
    p = dict(p)
    if name == "KNN":
        sc = p.pop("scale", False)
        m = KNeighborsClassifier(n_jobs=NJ, **p)
        return make_pipeline(StandardScaler(), m) if sc else m
    if name == "RF": return RandomForestClassifier(random_state=seed, n_jobs=NJ, **p)
    if name == "XGB": return xgb.XGBClassifier(random_state=seed, n_jobs=NJ, tree_method="hist", **p)
    if name == "LGBM": return lgb.LGBMClassifier(random_state=seed, n_jobs=NJ, verbose=-1, **p)


GRID = {"KNN": [dict(n_neighbors=k, weights=w, scale=s) for k in [1, 3, 5, 7, 9, 15] for w in ["uniform", "distance"] for s in [False, True]],
        "RF": [dict(n_estimators=300, max_features=f, min_samples_leaf=l) for f in ["sqrt", None] for l in [1, 3]],
        "XGB": [dict(n_estimators=n, max_depth=d, learning_rate=0.1) for n in [100, 300] for d in [3, 6]],
        "LGBM": [dict(n_estimators=n, num_leaves=l, learning_rate=0.1) for n in [100, 300] for l in [15, 31]]}

a = np.loadtxt(f"{ROOT}/uci_mirror/wifi_localization.txt")
X, y = a[:, :7], a[:, 7].astype(int) - 1
outer = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=0)
res = {}
for name in ["KNN", "RF", "XGB", "LGBM"]:
    rec = {"default": {"acc": [], "f1": []}, "tuned": {"acc": [], "f1": []}}
    for i, (tr, te) in enumerate(outer.split(X, y)):
        m = clf(name, {}, i).fit(X[tr], y[tr]); yh = m.predict(X[te])
        rec["default"]["acc"].append(accuracy_score(y[te], yh)); rec["default"]["f1"].append(f1_score(y[te], yh, average="macro"))
        inner = StratifiedKFold(3, shuffle=True, random_state=i)
        best = None
        for p in GRID[name]:
            sc = np.mean([accuracy_score(y[tr][d], clf(name, p, i).fit(X[tr][c], y[tr][c]).predict(X[tr][d])) for c, d in inner.split(X[tr], y[tr])])
            if best is None or sc > best[0]: best = (sc, p)
        m = clf(name, best[1], i).fit(X[tr], y[tr]); yh = m.predict(X[te])
        rec["tuned"]["acc"].append(accuracy_score(y[te], yh)); rec["tuned"]["f1"].append(f1_score(y[te], yh, average="macro"))
    res[name] = {c: {k: [float(np.mean(v)), float(np.std(v))] for k, v in rec[c].items()} | {"fold_acc": rec[c]["acc"]} for c in rec}
    print(name, {c: round(res[name][c]["acc"][0] * 100, 2) for c in rec}, flush=True)
for name in ["RF", "XGB", "LGBM"]:
    res[name]["tuned"]["p_vs_knn"] = float(wilcoxon(res["KNN"]["tuned"]["fold_acc"], res[name]["tuned"]["fold_acc"], zero_method="zsplit").pvalue)
json.dump(res, open(OUT, "w"), indent=1)
print({n: res[n]["tuned"].get("p_vs_knn") for n in res})
