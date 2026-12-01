"""P4 cold-score calibration, development on dev seeds 0 to 2 only (user decision 11/19, option 2).

Why. On P4 the cold columns of the KR-EASE weight matrix come only from the prior term
(B[:, j] = mu Q P[:, j] minus the diagonal correction), so their scores are far smaller than the
scores of warm techniques and cold techniques almost never reach the top 20, although their
order among cold candidates is informative (post hoc diagnostic on seeds 5 to 9).

Candidate forms (cold columns of B only, warm columns untouched, alpha chosen on the P4 validation
fold of the same seed).
  scale   B[:, c] *= alpha
  norm    B[:, c] *= alpha * median_warm ||B[:, k]|| / ||B[:, c]||   (per cold column)
  prop    B[:, c] = alpha * B[:, warm] @ Pc,  Pc = P[warm, c] with columns normalised to sum 1
Selection rule (same shape as the handoff tail criterion). maximise validation cold R@20 subject to
validation all-target R@20 >= all-target R@20 of the uncalibrated model - 0.01.

Reported per seed on the P4 validation and test folds of dev seeds. cold R@20, all-target R@20,
mean number of cold items in the top 20. References. uncalibrated KR-EASE, prior-only scores
(S = obs @ P), random ranking (expected). Nothing here touches seeds 5 to 9 or new seeds.

usage. bin/py src/eval/p4_calib_dev.py --out results/probe/P4_calib_dev
"""
import argparse
import csv
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.eval import common as C  # noqa: E402
from src.eval import metrics as M  # noqa: E402
from src.models import linear as L  # noqa: E402

ALPHAS = {"scale": [1, 3, 10, 30, 100, 300, 1000, 3000],
          "norm": [0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0],
          "prop": [0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0]}   # dev round 2. round 1 (0.1 to 2.0) hit 2.0


def calibrate(B, P, cold, form, alpha):
    B = B.copy()
    warm = ~cold
    if form == "scale":
        B[:, cold] *= alpha
    elif form == "norm":
        nw = np.median(np.linalg.norm(B[:, warm], axis=0))
        nc = np.linalg.norm(B[:, cold], axis=0)
        B[:, cold] *= alpha * nw / np.maximum(nc, 1e-12)
    elif form == "prop":
        Pc = P[np.ix_(warm, cold)]
        Pc = Pc / np.maximum(Pc.sum(0, keepdims=True), 1e-12)
        B[:, cold] = alpha * (B[:, warm] @ Pc)
        np.fill_diagonal(B, 0.0)
    return B


def measure(S, fold, freq, cold):
    allf = dataclasses.replace(fold, target_mask=None)
    rc = M.evaluate(S, fold, freq)
    ra = M.evaluate(S, allf, freq)
    Sx = np.where(fold.obs > 0, -np.inf, S)
    top = np.argsort(-Sx, axis=1, kind="stable")[:, :20]
    return {"coldR@20": rc["R@20"], "coldR@50": rc["R@50"], "allR@20": ra["R@20"],
            "cold_in_top20": float(cold[top].sum(1).mean())}


def random_expected(fold, cold):
    obs, hid = fold.obs > 0, (fold.hid > 0) & cold[None, :]
    v = hid.sum(1) > 0
    ncand = (~obs[v]).sum(1)
    return {"coldR@20": float(np.mean(np.minimum(20, ncand) / ncand)),
            "coldR@50": float(np.mean(np.minimum(50, ncand) / ncand)),
            "cold_in_top20": float(np.mean((cold[None, :] & ~obs).sum(1) / (~obs).sum(1) * 20))}


ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, nargs="+", default=list(C.DEV_SEEDS))
ap.add_argument("--prior", default="th")
ap.add_argument("--out", required=True)
ap.add_argument("--cold-def", default="zero", choices=["zero", "meta"],
                help="columns the extension touches. zero = zero training frequency (deployable, used by the registry model), meta = the removed 10 percent only (oracle, dev round 1 and 2)")
a = ap.parse_args()
assert all(s in C.DEV_SEEDS for s in a.seeds), "development uses dev seeds only"

mname = f"krease_{a.prior}"
rows = []
for seed in a.seeds:
    s = C.split("P4", seed)
    cold = s.meta["cold"]                       # P4 targets
    ext = s.Xtr.sum(0) == 0 if a.cold_def == "zero" else cold   # columns the extension changes
    freq = s.Xfit.sum(0)
    P = C.priors(s, [a.prior])[a.prior]
    sel = json.loads((C.SELECTED / "P1" / f"seed{seed}" / f"{mname}.json").read_text())["selected"]
    base = {"seed": seed, "n_cold": int(cold.sum())}
    for fname, fold in (("val", s.val), ("test", s.test)):
        rows.append({**base, "fold": fname, "criterion": "-", "model": "random (expected)", "form": "-",
                     "alpha": "", **random_expected(fold, cold)})
        rows.append({**base, "fold": fname, "criterion": "-", "model": "prior only", "form": "-", "alpha": "",
                     **measure(L.score(fold.obs, P), fold, freq, cold)})
    for crit in ("overall", "tail"):
        hp = sel[crit]
        B0 = L.fit_krease(s.Xtr, hp["lam"], hp["mu"], P)
        g = hp.get("gamma", 0.0)
        res = {}
        for form, alphas in ALPHAS.items():
            for al in alphas:
                B = calibrate(B0, P, ext, form, al)
                for fname, fold in (("val", s.val), ("test", s.test)):
                    res[(form, al, fname)] = measure(L.score(fold.obs, B, freq, g), fold, freq, cold)
        r0 = {fname: measure(L.score(fold.obs, B0, freq, g), fold, freq, cold)
              for fname, fold in (("val", s.val), ("test", s.test))}
        for fname in ("val", "test"):
            rows.append({**base, "fold": fname, "criterion": crit, "model": mname, "form": "none", "alpha": "",
                         **r0[fname], "hp": json.dumps(hp)})
        floor = r0["val"]["allR@20"] - C.TAIL_LOSS
        for form, alphas in ALPHAS.items():
            ok = [al for al in alphas if res[(form, al, "val")]["allR@20"] >= floor]
            pick = max(ok, key=lambda al: (res[(form, al, "val")]["coldR@20"], -al)) if ok else None
            for al in alphas:
                for fname in ("val", "test"):
                    rows.append({**base, "fold": fname, "criterion": crit, "model": mname, "form": form,
                                 "alpha": al, "selected": int(al == pick), **res[(form, al, fname)],
                                 "hp": json.dumps(hp)})

out = Path(a.out)
out.parent.mkdir(parents=True, exist_ok=True)
keys = list(dict.fromkeys(k for r in rows for k in r))
with open(str(out) + "_rows.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=keys)
    w.writeheader()
    for r in rows:
        w.writerow({k: (f"{x:.4f}" if isinstance(x, float) else x) for k, x in r.items()})

# summary. per criterion and form, the val-selected alpha per seed, then mean over dev seeds
print(f"dev seeds {a.seeds}, mean over seeds (val-selected alpha per seed)")
print(f"{'criterion':8s} {'form':18s} {'fold':5s} coldR@20 coldR@50 allR@20 cold_in_top20  alphas")
for crit in ("-", "overall", "tail"):
    for form in ("-", "none", *ALPHAS):
        for fname in ("val", "test"):
            sub = [r for r in rows if r["criterion"] == crit and r["form"] == form and r["fold"] == fname
                   and (form in ("-", "none") or r.get("selected") == 1)]
            for model in dict.fromkeys(r["model"] for r in sub):
                ss = [r for r in sub if r["model"] == model]
                if not ss:
                    continue
                vals = {k: np.mean([r[k] for r in ss if k in r]) if any(k in r for r in ss) else float("nan")
                        for k in ("coldR@20", "coldR@50", "allR@20", "cold_in_top20")}
                lab = model if form in ("-",) else form
                print(f"{crit:8s} {lab:18s} {fname:5s} {vals['coldR@20']:.3f}    {vals['coldR@50']:.3f}    "
                      f"{vals['allR@20']:.3f}   {vals['cold_in_top20']:.2f}   "
                      + ",".join(str(r["alpha"]) for r in ss))
print("wrote", str(out) + "_rows.csv")
