"""E3. Recall@20 by training-frequency bin, from the saved top-50 lists of test runs
(observed items removed). Item-level (micro) recall inside a bin. Point estimate is the
mean over seeds, 95% interval from a seed-stratified bootstrap over test reports.

usage. bin/py src/eval/e3_bins.py --protocol P1 --models ease lightgcn krease_th \
           --criteria overall overall tail --out results/tables/E3_P1_bins
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.eval import common as C  # noqa: E402

BINS = [(0, 5), (5, 20), (20, 100), (100, 500), (500, 10 ** 9)]
LABEL = ["<5", "5-19", "20-99", "100-499", ">=500"]

ap = argparse.ArgumentParser()
ap.add_argument("--protocol", required=True)
ap.add_argument("--models", nargs="+", required=True)
ap.add_argument("--criteria", nargs="+", default=None)
ap.add_argument("--seeds", type=int, nargs="+", default=list(C.TEST_SEEDS))
ap.add_argument("--k", type=int, default=20)
ap.add_argument("--B", type=int, default=1000)
ap.add_argument("--out", required=True)
a = ap.parse_args()
crits = a.criteria or ["overall"] * len(a.models)


def per_seed(seed):
    s = C.split(a.protocol, seed)
    freq = s.Xfit.sum(0)
    binid = np.full(len(freq), -1)
    for b, (lo, hi) in enumerate(BINS):
        binid[(freq >= lo) & (freq < hi)] = b
    hid = s.test.hid
    if s.test.target_mask is not None:
        hid = hid * s.test.target_mask[None, :]
    return s, freq, binid, hid


rows = []
cache = {seed: per_seed(seed) for seed in a.seeds}
for model, crit in zip(a.models, crits):
    hits_all, tot_all = [], []        # per seed. (reports x bins) hit counts and target counts
    for seed in a.seeds:
        s, freq, binid, hid = cache[seed]
        z = np.load(C.RUNS / a.protocol / f"seed{seed}" / f"{model}__{crit}.npz")
        assert np.array_equal(z["fold_rows"], s.test.rows)
        top = z["top50_excl"][:, :a.k].astype(int)
        inTop = np.zeros_like(hid, dtype=bool)
        np.put_along_axis(inTop, top, True, axis=1)
        H = np.zeros((len(hid), len(BINS)))
        T = np.zeros((len(hid), len(BINS)))
        for b in range(len(BINS)):
            m = (binid == b)[None, :]
            T[:, b] = (hid * m).sum(1)
            H[:, b] = (hid * m * inTop).sum(1)
        hits_all.append(H)
        tot_all.append(T)
    est = np.mean([H.sum(0) / np.maximum(T.sum(0), 1) for H, T in zip(hits_all, tot_all)], 0)
    rng = np.random.default_rng(12345)
    reps = np.empty((a.B, len(BINS)))
    for r in range(a.B):
        vals = []
        for H, T in zip(hits_all, tot_all):
            i = rng.integers(0, len(H), len(H))
            vals.append(H[i].sum(0) / np.maximum(T[i].sum(0), 1))
        reps[r] = np.mean(vals, 0)
    lo, hi = np.quantile(reps, [0.025, 0.975], axis=0)
    n_targets = np.mean([T.sum(0) for T in tot_all], 0)
    for b in range(len(BINS)):
        rows.append({"model": model, "criterion": crit, "bin": LABEL[b], "recall": est[b],
                     "lo": lo[b], "hi": hi[b], "targets_per_seed": n_targets[b]})
    print(f"{model:14s} {crit:7s} " + " ".join(f"{LABEL[b]} {est[b]:.3f}" for b in range(len(BINS))))

out = Path(a.out)
out.parent.mkdir(parents=True, exist_ok=True)
with open(str(out) + ".csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    for r in rows:
        w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})
print("wrote", str(out) + ".csv")
