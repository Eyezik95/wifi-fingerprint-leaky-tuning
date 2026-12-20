"""CNNLoc baseline for RSS fingerprint positioning (PyTorch, CPU).

Re-implementation of the CNNLoc positioning model (Song et al., IEEE Access 2019), following the authors'
public Keras code (github.com/XudongSong/CNNLoc-Access):
  * input transform: RSS < -95 dBm -> 0, otherwise ((95 + RSS) / 95) ** b with b = 2.8;
  * stacked auto-encoder Dense(128, elu) -> Dense(64, elu) with a mirrored decoder, pre-trained with MSE;
  * positioning head on the fine-tuned 64-d bottleneck: Dropout(0.7) -> Conv1D(99, 22) -> Conv1D(66, 22)
    -> Conv1D(33, 22) (elu, valid padding) -> Flatten -> Dense(2). The published model ends in an ELU;
    we use a linear output because the ELU saturated at -1 on SODIndoorLoc and training stalled;
  * targets min-max scaled to [0, 1]; RMSprop, learning rate 1e-3; batch size 66; MSE loss.
Training length is expressed in optimiser steps so that small and large radio maps get the same budget.
The published schedule (40 SAE epochs and 60 positioning epochs on UJIIndoorLoc's ~20k fingerprints)
corresponds to about 12,000 and 18,000 steps; these are the defaults. When tuning, the number of
positioning steps is chosen by early stopping on the internal hold-out (evaluated every 1,000 steps,
patience 4, at most 18,000 steps), exactly as boosting rounds are chosen for XGBoost and LightGBM.
"""
import numpy as np
import torch
import torch.nn as nn

torch.set_num_threads(2)

DEFAULT = dict(opt="rmsprop", lr=1e-3, dropout=0.7, steps_sae=12000, steps=18000, b=2.8)
EVAL_EVERY, PATIENCE, MAX_STEPS, BATCH = 1000, 4, 18000, 66


def transform(X, b):
    Z = np.where(X < -95, 0.0, ((95.0 + np.clip(X, -95, 0)) / 95.0) ** b)
    return Z.astype(np.float32)


class Net(nn.Module):
    def __init__(self, d, dropout):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d, 128), nn.ELU(), nn.Linear(128, 64), nn.ELU())
        self.dec = nn.Sequential(nn.Linear(64, 128), nn.ELU(), nn.Linear(128, d), nn.ELU())
        self.drop = nn.Dropout(dropout)
        self.conv = nn.Sequential(nn.Conv1d(1, 99, 22), nn.ELU(), nn.Conv1d(99, 66, 22), nn.ELU(),
                                  nn.Conv1d(66, 33, 22), nn.ELU())
        self.out = nn.Linear(33 * (64 - 3 * 21), 2)  # linear output: the published ELU output saturated at -1 and stalled training

    def forward(self, x):
        h = self.conv(self.drop(self.enc(x)).unsqueeze(1)).flatten(1)
        return self.out(h)


def _opt(params, p):
    return (torch.optim.RMSprop if p["opt"] == "rmsprop" else torch.optim.Adamax)(params, lr=p["lr"])


def _batches(n, gen):
    while True:
        perm = torch.randperm(n, generator=gen)
        for i in range(0, n, BATCH):
            yield perm[i:i + BATCH]


def fit_deep(p, X, y, seed, Xv=None, yv=None):
    """Returns (predict, steps). With a validation set, positioning steps are chosen by early stopping."""
    p = {**DEFAULT, **p}
    torch.manual_seed(seed); np.random.seed(seed)
    gen = torch.Generator().manual_seed(seed)
    Xt = torch.from_numpy(transform(X, p["b"]))
    lo, hi = y.min(0), y.max(0)
    Yt = torch.from_numpy(((y - lo) / (hi - lo)).astype(np.float32))
    net = Net(Xt.shape[1], p["dropout"])
    ae = nn.Sequential(net.enc, net.dec)
    lossf = nn.MSELoss()

    def predict(Z):
        net.eval()
        with torch.no_grad():
            out = net(torch.from_numpy(transform(Z, p["b"]))).numpy()
        net.train()
        return out * (hi - lo) + lo

    net.train()
    opt, it = _opt(ae.parameters(), p), _batches(len(Xt), gen)
    for _ in range(int(p["steps_sae"])):
        idx = next(it); opt.zero_grad(); lossf(ae(Xt[idx]), Xt[idx]).backward(); opt.step()
    opt, it = _opt(net.parameters(), p), _batches(len(Xt), gen)
    early = Xv is not None
    total = MAX_STEPS if early else int(p["steps"])
    best, best_step, best_state, bad = np.inf, total, None, 0
    for s in range(1, total + 1):
        idx = next(it); opt.zero_grad(); lossf(net(Xt[idx]), Yt[idx]).backward(); opt.step()
        if early and s % EVAL_EVERY == 0:
            e = float(np.sqrt(((predict(Xv) - yv) ** 2).sum(1)).mean())
            if e < best:
                best, best_step, bad = e, s, 0
                best_state = {k: v.clone() for k, v in net.state_dict().items()}
            else:
                bad += 1
                if bad >= PATIENCE: break
    if early: net.load_state_dict(best_state)
    return predict, (best_step if early else None)
