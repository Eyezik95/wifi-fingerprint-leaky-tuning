"""Quantifies why row-level hold-out leaks on each positioning dataset.

usage: python leak_analysis.py DATA_ROOT OUT_JSON
For the same 20% hold-out used for tuning:
  m_med       median fingerprints per reference location
  pi_theory   1 - q^(m-1) averaged over held-out rows (q = 0.2): chance that a held-out row's location
              also appears in the tuning-training part under a random row split
  pi_row / pi_grp  observed share of held-out rows whose location appears in the training part
  nn_same_row / nn_same_grp  share of held-out rows whose nearest training fingerprint (Euclidean, dBm)
              comes from the same location
  nn1_err_row / nn1_err_grp  mean 2-D error of 1-NN on the held-out rows
"""
import sys, os, json, importlib.util, tempfile
import numpy as np
from sklearn.model_selection import train_test_split, GroupShuffleSplit
from sklearn.neighbors import NearestNeighbors

ROOT, OUT = sys.argv[1:3]
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("pos", f"{HERE}/positioning.py")
sys.argv = ["pos", ROOT, os.path.join(tempfile.gettempdir(), "pos_tmp"), "UJI", "KNN"]
P = importlib.util.module_from_spec(spec); spec.loader.exec_module(P)
q = 0.2
res = {}
for ds in ["UJI", "HCXY", "SYL", "TUT"]:
    X, y, _, _, g, info = P.load(ds)
    cnt = np.bincount(g)
    out = {"m_med": float(np.median(cnt)), "n_locations": int(len(cnt))}
    splits = {"row": train_test_split(np.arange(len(X)), test_size=q, random_state=0),
              "grp": next(GroupShuffleSplit(1, test_size=q, random_state=0).split(X, groups=g))}
    out["pi_theory"] = float(np.mean(1 - q ** (cnt[g[splits["row"][1]]] - 1)))
    for k, (a, b) in splits.items():
        seen = np.isin(g[b], np.unique(g[a]))
        nn = NearestNeighbors(n_neighbors=1, n_jobs=2).fit(X[a])
        j = nn.kneighbors(X[b], return_distance=False)[:, 0]
        out[f"pi_{k}"] = float(seen.mean())
        out[f"nn_same_{k}"] = float((g[a][j] == g[b]).mean())
        out[f"nn1_err_{k}"] = float(np.sqrt(((y[a][j] - y[b]) ** 2).sum(1)).mean())
    res[ds] = out
    print(ds, {k: round(v, 4) for k, v in out.items()}, flush=True)
json.dump(res, open(OUT, "w"), indent=1)
