"""Positioning experiments: default vs row-level-tuned vs location-grouped-tuned.

usage: python positioning.py DATA_ROOT OUT_DIR DATASET MODEL
DATASET in {UJI, TUT, HCXY, SYL}; MODEL in {KNN, RF, XGB, LGBM, MLP, CNNLOC}
Writes OUT_DIR/DATASET_MODEL.json and per-seed test predictions (.npy).
Protocol (same as the manuscript): undetected AP (+100) -> -105 dBm; drop APs never heard in training;
one regressor per coordinate for trees/KNN (MLP predicts both); internal split = 20% hold-out of the training
partition, either random rows or whole reference locations; boosters early-stop on that hold-out; final refit
on the full training partition; stochastic models with seeds 0-4; test partition used once.
"""
import sys, os, json, time, warnings
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split, GroupShuffleSplit
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.compose import TransformedTargetRegressor
import xgboost as xgb, lightgbm as lgb

warnings.filterwarnings("ignore")
ROOT, OUT, DS, MODEL = sys.argv[1:5]
STAGE = sys.argv[5] if len(sys.argv) > 5 else "all"  # all | tune | test
NULL, SEEDS, NJ = -105.0, [0, 1, 2, 3, 4], 2
os.makedirs(OUT, exist_ok=True)


def groups_of(xy, extra=None):
    k = pd.Series(np.round(xy[:, 0], 2)).astype(str) + "_" + pd.Series(np.round(xy[:, 1], 2)).astype(str)
    if extra is not None: k = k + "_" + pd.Series(extra).astype(str)
    return pd.factorize(k)[0]


def load(ds):
    if ds == "UJI":
        p = f"{ROOT}/dnn-based_indoor_localization/data/ujiindoorloc"
        tr, te = pd.read_csv(f"{p}/trainingdata.csv"), pd.read_csv(f"{p}/validationdata.csv")
        w = [c for c in tr.columns if c.startswith("WAP")]
        Xtr, Xte = tr[w].values.astype(float), te[w].values.astype(float)
        ytr, yte = tr[["LONGITUDE", "LATITUDE"]].values, te[["LONGITUDE", "LATITUDE"]].values
        g = groups_of(ytr, tr.FLOOR.values)
    elif ds == "TUT":
        p = f"{ROOT}/dnn-based_indoor_localization/data/tut"
        rd = lambda f: pd.read_csv(f"{p}/{f}", header=None).values
        Xtr, Xte = rd("Training_rss_21Aug17.csv").astype(float), rd("Test_rss_21Aug17.csv").astype(float)
        Ctr, Cte = rd("Training_coordinates_21Aug17.csv"), rd("Test_coordinates_21Aug17.csv")
        ytr, yte = Ctr[:, :2], Cte[:, :2]
        g = groups_of(ytr, np.round(Ctr[:, 2], 1))
    else:
        p = f"{ROOT}/SODIndoorLoc/{ds}"
        tr, te = pd.read_csv(f"{p}/Training_{ds}_AP_30.csv"), pd.read_csv(f"{p}/Testing_{ds}_AP.csv")
        w = [c for c in tr.columns if c.startswith("MAC")]
        Xtr, Xte = tr[w].values.astype(float), te[w].values.astype(float)
        ytr, yte = tr[["ECoord", "NCoord"]].values, te[["ECoord", "NCoord"]].values
        g = groups_of(ytr, tr.FloorID.values)
    Xtr[Xtr == 100] = NULL; Xte[Xte == 100] = NULL
    keep = (Xtr != NULL).any(axis=0)
    info = dict(n_train=len(Xtr), n_test=len(Xte), n_aps=int(Xtr.shape[1]), n_aps_kept=int(keep.sum()),
                n_locations=int(g.max() + 1), median_fp_per_location=float(np.median(np.bincount(g))))
    return Xtr[:, keep], ytr, Xte[:, keep], yte, g, info


def make(name, p, seed):
    p = dict(p)
    if name == "KNN": return KNeighborsRegressor(n_jobs=NJ, **p)
    if name == "RF": return RandomForestRegressor(random_state=seed, n_jobs=NJ, **p)
    if name == "XGB": return xgb.XGBRegressor(random_state=seed, n_jobs=NJ, tree_method="hist", **p)
    if name == "LGBM": return lgb.LGBMRegressor(random_state=seed, n_jobs=NJ, verbose=-1, **p)
    if name == "MLP":
        return TransformedTargetRegressor(regressor=make_pipeline(StandardScaler(), MLPRegressor(random_state=seed, **p)),
                                          transformer=StandardScaler())


DEFAULTS = {"KNN": {}, "RF": {}, "XGB": {}, "LGBM": {}, "MLP": {"max_iter": 300}, "CNNLOC": {}}
DEEP = ("CNNLOC",)


def grid(name):
    if name in DEEP:  # published CNNLoc configuration; training length chosen by early stopping
        return [dict()]
    rng = np.random.default_rng({"KNN": 0, "RF": 1, "XGB": 2, "LGBM": 3, "MLP": 4}[name])
    if name == "KNN":
        return [dict(n_neighbors=k, weights=w, metric=m) for k in [1, 3, 5, 7, 9, 11, 15, 20, 30]
                for w in ["uniform", "distance"] for m in ["euclidean", "manhattan"]]
    if name == "RF":
        return [dict(n_estimators=300, max_features=f, min_samples_leaf=l) for f in ["sqrt", 0.1, 0.3] for l in [1, 2, 5]]
    if name == "XGB":
        sp = dict(learning_rate=[0.05, 0.1], max_depth=[4, 6, 8, 10], subsample=[0.8, 1.0], colsample_bytree=[0.3, 0.5, 0.8],
                  min_child_weight=[1, 5], reg_lambda=[1.0, 5.0])
    if name == "LGBM":
        sp = dict(learning_rate=[0.05, 0.1], num_leaves=[15, 31, 63, 127], subsample=[0.8, 1.0], subsample_freq=[1],
                  colsample_bytree=[0.3, 0.5, 0.8], min_child_samples=[5, 10, 20], reg_lambda=[0.0, 1.0])
    if name == "MLP":
        sp = dict(hidden_layer_sizes=[(128,), (256,), (256, 128), (512, 256)], alpha=[1e-4, 1e-3, 1e-2],
                  learning_rate_init=[1e-3, 3e-3], batch_size=[128, 256], max_iter=[300])
    out = []
    for _ in range(10):
        out.append({k: (v[rng.integers(len(v))] if not isinstance(v[0], tuple) else v[rng.integers(len(v))]) for k, v in sp.items()})
    return out


def fit(name, p, X, y, seed, Xv=None, yv=None):
    """Returns predictor function and boosting iterations used (if early stopping)."""
    if name == "MLP":
        m = make(name, p, seed); m.fit(X, y); return (lambda Z: m.predict(Z)), None
    if name in DEEP:
        from deep import fit_deep
        q = {k: v for k, v in p.items()}
        return fit_deep(q, X, y, seed, Xv, yv)
    ms, its = [], []
    for j in range(2):
        q = dict(p)
        if name in ("XGB", "LGBM") and "n_estimators" not in q and Xv is not None:
            q["n_estimators"] = 2000
            if name == "XGB":
                m = make(name, {**q, "early_stopping_rounds": 50}, seed); m.fit(X, y[:, j], eval_set=[(Xv, yv[:, j])], verbose=False)
                its.append(int(m.best_iteration) + 1)
            else:
                m = make(name, q, seed); m.fit(X, y[:, j], eval_set=[(Xv, yv[:, j])], callbacks=[lgb.early_stopping(50, verbose=False)])
                its.append(int(m.best_iteration_))
        else:
            m = make(name, q, seed); m.fit(X, y[:, j])
        ms.append(m)
    return (lambda Z: np.column_stack([m.predict(Z) for m in ms])), (int(np.median(its)) if its else None)


err = lambda y, yh: np.sqrt(((y - yh) ** 2).sum(1))


def summary(e):
    return dict(mean=float(e.mean()), median=float(np.median(e)), p90=float(np.percentile(e, 90)))


def main():
    Xtr, ytr, Xte, yte, g, info = load(DS)
    path = f"{OUT}/{DS}_{MODEL}.json"
    res = json.load(open(path)) if os.path.exists(path) else {"info": info}
    stoch = MODEL != "KNN"
    splits = {"row": train_test_split(np.arange(len(Xtr)), test_size=0.2, random_state=0),
              "grouped": next(GroupShuffleSplit(1, test_size=0.2, random_state=0).split(Xtr, groups=g))}
    conds = [("default", DEFAULTS[MODEL], None)]
    for sname, (a, b) in splits.items():
        if f"{sname}_tuned" in res and "params" in res[f"{sname}_tuned"]:
            conds.append((f"{sname}_tuned", res[f"{sname}_tuned"]["params"], None)); continue
        t0 = time.time(); scores = []
        for p in grid(MODEL):
            f, it = fit(MODEL, p, Xtr[a], ytr[a], 0, Xtr[b], ytr[b])
            scores.append((float(err(ytr[b], f(Xtr[b])).mean()), p, it))
        scores.sort(key=lambda s: s[0])
        best_e, best_p, best_it = scores[0]
        if best_it: best_p = {**best_p, ("steps" if MODEL in DEEP else "n_estimators"): best_it}
        res[f"{sname}_tuned"] = dict(params={k: (list(v) if isinstance(v, tuple) else v) for k, v in best_p.items()},
                                     internal=best_e, tune_seconds=time.time() - t0)
        print(DS, MODEL, sname, "internal", round(best_e, 3), best_p, flush=True)
        conds.append((f"{sname}_tuned", res[f"{sname}_tuned"]["params"], None))
        json.dump(res, open(path, "w"), indent=1)
    if STAGE == "tune": return
    for cname, p, _ in conds:
        if "test" in res.get(cname, {}): continue
        p = {k: (tuple(v) if isinstance(v, list) else v) for k, v in p.items()}
        runs, preds = [], []
        for s in ((SEEDS[:3] if MODEL in DEEP else SEEDS) if stoch else [0]):
            t0 = time.time(); f, _ = fit(MODEL, p, Xtr, ytr, s); ft = time.time() - t0
            yh = f(Xte); preds.append(yh); runs.append({**summary(err(yte, yh)), "fit_seconds": ft})
        P = np.mean(preds, axis=0); np.save(f"{OUT}/{DS}_{MODEL}_{cname}.npy", P)
        res.setdefault(cname, {})["test"] = {k: [float(np.mean([r[k] for r in runs])), float(np.std([r[k] for r in runs]))] for k in runs[0]}
        res[cname]["test_seed_avg_pred"] = summary(err(yte, P))
        print(DS, MODEL, cname, {k: round(v[0], 3) for k, v in res[cname]["test"].items()}, flush=True)
        json.dump(res, open(path, "w"), indent=1)


if __name__ == "__main__":
    main()
