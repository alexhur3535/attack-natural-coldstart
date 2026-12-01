"""E14. Prior reach and influence on hidden rare targets (post hoc, pre-registered 2026-11-21, amended the same
day before running). Locked krease_th, ease_mr and ease (overall) are refit on Xfit and must reproduce the saved
top-50 lists exactly. No tuning, no selection.

For each hidden rare target (u, j), Xfit freq < 20.
  c      = sum over observed i of P_th[i, j]                      (direct prior mass)
  delta  = [x_u (B_KR - B_EASE(lam + mu))]_j                       (knowledge term of eq. 3, raw scale)
  hop2   = [x_u P P]_j > 0                                         (two-hop reach, reported for c = 0)
  ranks  among non-observed candidates under the locked scoring (z-score and popularity penalty)
  cls    E13 class (PC, SIB, UNR)
Bins c = 0, 0 < c <= t, c > t, t = median positive c over P1 rare targets (seeds 5-9), reused for P2, P3.
Bootstrap CIs resample test reports within seed (1,000, rng 12345).

usage. bin/py src/eval/e14_influence.py   (also runs P3R when its locked runs exist, see --protocols)
writes results/tables/E14_targets.csv, E14_bins.csv
"""
import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.eval import common as C  # noqa: E402
from src.models import linear as L  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--protocols", nargs="+", default=["P1", "P2", "P3"])
a = ap.parse_args()
SEEDS = list(C.TEST_SEEDS)
T = C.ROOT / "results" / "tables"
ds = C.data()
base = np.array([t.split(".")[0] for t in ds.techs])
is_sub = np.array(["." in t for t in ds.techs])


def classify(obs_idx, j):
    same = [o for o in obs_idx if base[o] == base[j] and o != j]
    if not same:
        return "UNR"
    return "PC" if any(is_sub[j] != is_sub[o] for o in same) else "SIB"


def hp(proto, seed, m):
    return json.loads((C.LOCKED / proto / f"seed{seed}" / f"{m}.json").read_text())["selected"]["overall"]


def ranks(S, obs):
    Sx = np.where(obs > 0, -np.inf, S)
    order = np.argsort(-Sx, axis=1, kind="stable")
    R = np.empty_like(order)
    np.put_along_axis(R, order, np.arange(1, S.shape[1] + 1)[None, :].repeat(len(S), 0), axis=1)
    return R, order[:, :50]


recs = []
for proto in a.protocols:
    for seed in SEEDS:
        s = C.split(proto, seed)
        X, freq = s.Xfit, s.Xfit.sum(0)
        P = C.priors(s, ["th"])["th"]
        hk, hm, he = hp(proto, seed, "krease_th"), hp(proto, seed, "ease_mr"), hp(proto, seed, "ease")
        assert abs(hm["lam"] - (hk["lam"] + hk["mu"])) < 1e-9 and hm.get("gamma", 0) == hk.get("gamma", 0)
        Bk = L.fit_krease(X, hk["lam"], hk["mu"], P)
        Bm, Be = L.fit_ease(X, hm["lam"]), L.fit_ease(X, he["lam"])
        obs = s.test.obs
        out = {}
        for m, B, h in (("krease_th", Bk, hk), ("ease_mr", Bm, hm), ("ease", Be, he)):
            S = L.score(obs, B, freq, h.get("gamma", 0.0))
            R, top = ranks(S, obs)
            saved = np.load(C.RUNS / proto / f"seed{seed}" / f"{m}__overall.npz")["top50_excl"].astype(int)
            # equal lists, or differences only inside exact score ties (BLAS thread order can flip a tie)
            Sx = np.where(obs > 0, -np.inf, S)
            ok = np.allclose(np.take_along_axis(Sx, top, 1), np.take_along_axis(Sx, saved, 1), rtol=0, atol=1e-9)
            assert ok, (proto, seed, m, "refit does not reproduce the saved run")
            n_tie = int((top != saved).any(1).sum())
            if n_tie:
                print(f"  {proto} seed{seed} {m}. {n_tie} reports differ only inside exact ties", flush=True)
            out[m] = R
        D = obs @ (Bk - Bm)
        Cm = obs @ P
        H2 = (obs @ P @ P) > 0
        rare = freq < 20
        for i in range(len(s.test.rows)):
            oi = np.flatnonzero(obs[i] > 0)
            for j in np.flatnonzero((s.test.hid[i] > 0) & rare):
                recs.append({"protocol": proto, "seed": seed, "report": i, "target": ds.techs[j], "freq": int(freq[j]),
                             "cls": classify(oi, j), "c": float(Cm[i, j]), "delta": float(D[i, j]),
                             "hop2": int(H2[i, j]), "rank_kr": int(out["krease_th"][i, j]),
                             "rank_mr": int(out["ease_mr"][i, j]), "rank_ease": int(out["ease"][i, j]),
                             "mu": hk["mu"]})
        with open(C.AUDIT, "a") as f:
            f.write(json.dumps({"event": "analysis", "time": datetime.now(timezone.utc).isoformat(),
                                "protocol": proto, "seed": seed, "name": "E14 prior reach and influence",
                                "git": C.git_rev(), "git_dirty": C.git_dirty(), "post_hoc": True,
                                "text": "refit of locked configs, no model selection"}) + "\n")
    print(proto, "done", flush=True)

with open(T / "E14_targets.csv" if a.protocols == ["P1", "P2", "P3"] else T / "E14_targets_extra.csv",
          "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(recs[0]))
    w.writeheader()
    w.writerows(recs)

# threshold frozen from P1 (recomputed from the full P1 table when only extra protocols are run)
allp1 = recs if "P1" in a.protocols else list(csv.DictReader(open(T / "E14_targets.csv")))
cp = np.array([float(r["c"]) for r in allp1 if r["protocol"] == "P1" and float(r["c"]) > 0])
t = float(np.median(cp))
BINS = [("c=0", lambda c: c == 0), ("weak", lambda c: 0 < c <= t), ("strong", lambda c: c > t)]


def boot(rows, B=1000, seed=12345):
    """hit@20 gain (krease_th - ease_mr) pooled over targets, reports resampled within seed."""
    rng = np.random.default_rng(seed)
    by = {}
    for r in rows:
        by.setdefault(r["seed"], {}).setdefault(r["report"], []).append(
            (r["rank_kr"] <= 20) - (r["rank_mr"] <= 20))
    groups = {sd: list(v.values()) for sd, v in by.items()}
    est = np.mean([g for v in groups.values() for x in v for g in x])
    reps = []
    for _ in range(B):
        vals = []
        for v in groups.values():
            idx = rng.integers(0, len(v), len(v))
            for k in idx:
                vals.extend(v[k])
        reps.append(np.mean(vals))
    lo, hi = np.quantile(reps, [0.025, 0.975])
    return est, lo, hi, np.array(reps)


rows_out, reps_keep = [], {}
for proto in a.protocols:
    R = [r for r in recs if r["protocol"] == proto]
    for scope in ("all", "UNR"):
        Rs = R if scope == "all" else [r for r in R if r["cls"] == "UNR"]
        for bn, f in BINS:
            rr = [r for r in Rs if f(r["c"])]
            if not rr:
                continue
            gain = np.array([r["rank_mr"] - r["rank_kr"] for r in rr])
            est, lo, hi, reps = boot(rr)
            reps_keep[(proto, scope, bn)] = reps
            row = {"protocol": proto, "scope": scope, "bin": bn, "n": len(rr),
                   "share_of_targets": f"{len(rr) / len(Rs):.4f}",
                   "hit20_kr": f"{np.mean([r['rank_kr'] <= 20 for r in rr]):.4f}",
                   "hit20_mr": f"{np.mean([r['rank_mr'] <= 20 for r in rr]):.4f}",
                   "hit20_ease": f"{np.mean([r['rank_ease'] <= 20 for r in rr]):.4f}",
                   "gain_kr_mr": f"{est:+.4f}", "gain_lo": f"{lo:+.4f}", "gain_hi": f"{hi:+.4f}",
                   "share_rank_up": f"{np.mean(gain > 0):.4f}", "share_rank_down": f"{np.mean(gain < 0):.4f}",
                   "median_rank_gain": f"{np.median(gain):.1f}",
                   "share_delta_pos": f"{np.mean([r['delta'] > 0 for r in rr]):.4f}",
                   "share_hop2": f"{np.mean([r['hop2'] for r in rr]):.4f}" if bn == "c=0" else "",
                   "cls_PC": sum(r["cls"] == "PC" for r in rr), "cls_SIB": sum(r["cls"] == "SIB" for r in rr),
                   "cls_UNR": sum(r["cls"] == "UNR" for r in rr), "t": f"{t:.4f}"}
            rows_out.append(row)
    rho_c = spearmanr([r["c"] for r in R], [r["rank_mr"] - r["rank_kr"] for r in R])
    rho_d = spearmanr([r["delta"] for r in R], [r["rank_mr"] - r["rank_kr"] for r in R])
    rows_out.append({"protocol": proto, "scope": "all", "bin": "spearman",
                     "n": len(R), "share_of_targets": "", "hit20_kr": "", "hit20_mr": "", "hit20_ease": "",
                     "gain_kr_mr": f"rho_c {rho_c.statistic:.3f}", "gain_lo": f"rho_delta {rho_d.statistic:.3f}",
                     "gain_hi": "", "share_rank_up": "", "share_rank_down": "", "median_rank_gain": "",
                     "share_delta_pos": "", "share_hop2": "", "cls_PC": "", "cls_SIB": "", "cls_UNR": "",
                     "t": f"{t:.4f}"})
# cross-protocol, within-bin difference of the gain (P1 minus other), independent bootstrap replicates
for other in [p for p in a.protocols if p != "P1"]:
    for scope in ("all", "UNR"):
        for bn, _ in BINS:
            k1, k2 = ("P1", scope, bn), (other, scope, bn)
            if k1 in reps_keep and k2 in reps_keep:
                d = reps_keep[k1] - reps_keep[k2]
                lo, hi = np.quantile(d, [0.025, 0.975])
                rows_out.append({"protocol": f"P1-{other}", "scope": scope, "bin": bn, "n": "",
                                 "share_of_targets": "", "hit20_kr": "", "hit20_mr": "", "hit20_ease": "",
                                 "gain_kr_mr": f"{d.mean():+.4f}", "gain_lo": f"{lo:+.4f}", "gain_hi": f"{hi:+.4f}",
                                 "share_rank_up": "", "share_rank_down": "", "median_rank_gain": "",
                                 "share_delta_pos": "", "share_hop2": "", "cls_PC": "", "cls_SIB": "", "cls_UNR": "",
                                 "t": f"{t:.4f}"})
name = "E14_bins.csv" if a.protocols == ["P1", "P2", "P3"] else "E14_bins_extra.csv"
with open(T / name, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows_out[0]))
    w.writeheader()
    w.writerows(rows_out)
for r in rows_out:
    print({k: v for k, v in r.items() if v != ""})
