"""Training-free leakage survey: the 1-NN leakage ratio R and the observed optimism of 1-NN on many radio maps.

usage: python leak_survey.py DATA_ROOT OUT_JSON
For each radio map (official training/test split), with a 20% internal hold-out (seed 0):
  m_med        median fingerprints per reference location (rounded coordinates + floor [+ building])
  pi_row       share of row-level held-out fingerprints whose location also appears in the training part
  nn_same_row  share whose nearest training fingerprint (Euclidean, dBm) is from the same location
  e_row, e_grp 1-NN mean 2-D internal error under row-level and location-grouped hold-out
  R            e_grp / e_row (Equation (4) of the paper)
  e_test       1-NN mean 2-D error on the official test set, trained on the full training partition
  opt_row, opt_grp  e_test / e_row and e_test / e_grp (how optimistic each internal estimate is)
Preprocessing as in positioning.py: undetected AP (+100) -> -105 dBm; APs never heard in training dropped.
"""
import sys, json
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.model_selection import train_test_split, GroupShuffleSplit
from sklearn.neighbors import KNeighborsRegressor

ROOT, OUT = sys.argv[1:3]
NULL = -105.0


def groups(df, x, y, extra):
    k = df[x].round(2).astype(str) + "_" + df[y].round(2).astype(str)
    for e in extra: k = k + "_" + df[e].astype(str)
    return pd.factorize(k)[0]


def sod(b, sheet, test):
    p = f"{ROOT}/SODIndoorLoc/{b}"
    tr, te = pd.read_csv(f"{p}/{sheet}"), pd.read_csv(f"{p}/{test}")
    w = [c for c in tr.columns if c.startswith("MAC")]
    return tr[w].values, tr[["ECoord", "NCoord"]].values, te[w].values, te[["ECoord", "NCoord"]].values, groups(tr, "ECoord", "NCoord", ["FloorID"])


def uji():
    p = f"{ROOT}/dnn-based_indoor_localization/data/ujiindoorloc"
    tr, te = pd.read_csv(f"{p}/trainingdata.csv"), pd.read_csv(f"{p}/validationdata.csv")
    w = [c for c in tr.columns if c.startswith("WAP")]
    c = ["LONGITUDE", "LATITUDE"]
    return tr[w].values, tr[c].values, te[w].values, te[c].values, groups(tr, *c, ["FLOOR"])


def tut():
    p = f"{ROOT}/dnn-based_indoor_localization/data/tut"
    rd = lambda f: pd.read_csv(f"{p}/{f}", header=None).values
    Ctr, Cte = rd("Training_coordinates_21Aug17.csv"), rd("Test_coordinates_21Aug17.csv")
    df = pd.DataFrame({"x": Ctr[:, 0], "y": Ctr[:, 1], "z": np.round(Ctr[:, 2], 1)})
    return rd("Training_rss_21Aug17.csv"), Ctr[:, :2], rd("Test_rss_21Aug17.csv"), Cte[:, :2], groups(df, "x", "y", ["z"])


def uts():
    tr, te = pd.read_csv(f"{ROOT}/uts/UTS_training.csv"), pd.read_csv(f"{ROOT}/uts/UTS_test.csv")
    w = [c for c in tr.columns if c.startswith("WAP")]
    c = ["Pos_x", "Pos_y"]
    return tr[w].values, tr[c].values, te[w].values, te[c].values, groups(tr, *c, ["Floor_ID", "Building_ID"])


SETS = {
    "UJIIndoorLoc": uji,
    "SOD-HCXY (pre-installed APs, 30 scans)": lambda: sod("HCXY", "Training_HCXY_AP_30.csv", "Testing_HCXY_AP.csv"),
    "SOD-HCXY (all APs, 30 scans)": lambda: sod("HCXY", "Training_HCXY_All_30.csv", "Testing_HCXY_All.csv"),
    "SOD-SYL (pre-installed APs, 30 scans)": lambda: sod("SYL", "Training_SYL_AP_30.csv", "Testing_SYL_AP.csv"),
    "SOD-SYL (all APs, 30 scans)": lambda: sod("SYL", "Training_SYL_All_30.csv", "Testing_SYL_All.csv"),
    "UTSIndoorLoc": uts,
    "TUT 2017": tut,
    "SOD-CETC331": lambda: sod("CETC331", "Training_CETC331.csv", "Testing_CETC331.csv"),
    "SOD-HCXY (pre-installed APs, averaged)": lambda: sod("HCXY", "Training_HCXY_AP_Avg.csv", "Testing_HCXY_AP.csv"),
    "SOD-SYL (pre-installed APs, averaged)": lambda: sod("SYL", "Training_SYL_AP_Avg.csv", "Testing_SYL_AP.csv"),
}

res = {}
for name, f in SETS.items():
    X, y, Xt, yt, g = f()
    X, Xt = X.astype(float), Xt.astype(float)
    X[X == 100] = NULL; Xt[Xt == 100] = NULL
    keep = (X != NULL).any(0); X, Xt = X[:, keep], Xt[:, keep]
    err = lambda a, b: float(np.sqrt(((a - b) ** 2).sum(1)).mean())
    out = dict(n_train=len(X), n_test=len(Xt), n_aps=int(keep.sum()), n_locations=int(g.max() + 1),
               m_med=float(np.median(np.bincount(g))))
    for k, (a, b) in {"row": train_test_split(np.arange(len(X)), test_size=0.2, random_state=0),
                      "grp": next(GroupShuffleSplit(1, test_size=0.2, random_state=0).split(X, groups=g))}.items():
        m = KNeighborsRegressor(1, n_jobs=2).fit(X[a], y[a])
        j = m.kneighbors(X[b], return_distance=False)[:, 0]
        out[f"pi_{k}"] = float(np.isin(g[b], np.unique(g[a])).mean())
        out[f"nn_same_{k}"] = float((g[a][j] == g[b]).mean())
        out[f"e_{k}"] = err(y[a][j], y[b])
    out["R"] = out["e_grp"] / out["e_row"]
    out["e_test"] = err(KNeighborsRegressor(1, n_jobs=2).fit(X, y).predict(Xt), yt)
    out["opt_row"], out["opt_grp"] = out["e_test"] / out["e_row"], out["e_test"] / out["e_grp"]
    res[name] = out
    print(f"{name:42s} m={out['m_med']:5.1f} pi={out['pi_row']:.3f} nn_same={out['nn_same_row']:.3f} "
          f"e_row={out['e_row']:.3f} e_grp={out['e_grp']:.3f} R={out['R']:.2f} test={out['e_test']:.2f} "
          f"opt_row={out['opt_row']:.2f} opt_grp={out['opt_grp']:.2f}", flush=True)
names = list(res)
rho, p = spearmanr([res[n]["R"] for n in names], [res[n]["opt_row"] for n in names])
res["_spearman_R_vs_opt_row"] = dict(rho=float(rho), p=float(p), n=len(names))
print("Spearman R vs row-level optimism:", round(rho, 3), p)
json.dump(res, open(OUT, "w"), indent=1)
