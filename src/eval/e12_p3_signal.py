"""E12. P3 failure analysis of locked models on the test folds (post hoc, pre-registered in the audit
log on 2026-11-21, no tuning, no selection).

(a) knowledge-only scores obs @ P on the P3 test folds, P = P_th (same as content_th) and P_dir
    (strict tactic-forward P_th, backward and same-tactic weight 0, row mass kept, the dropped
    dev idea of src/eval/dir_dev.py), gamma 0, frequencies from Xfit (as run_test.py)
(b) reachability. share of hidden rare targets (Xfit freq < 20) that get any P_th mass from an
    observed technique of the same report. P1 test folds are added as a structural contrast
    (link counts only, no scores)
(c) paired bootstrap (1,000, seed-stratified) of knowledge-only vs locked runs, Holm in the table
The mu x gamma sweep of the same analysis is src/eval/e8_sweep.py --protocol P3.
Each seed is logged as event 'analysis' in results/audit_log.jsonl.

usage. bin/py src/eval/e12_p3_signal.py
writes results/tables/E12_P3_signal.csv, E12_P3_signal_pairs.csv, E12_reach.csv
"""
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.eval import common as C  # noqa: E402
from src.eval import metrics as M  # noqa: E402
from src.eval import stats as ST  # noqa: E402

SEEDS = list(C.TEST_SEEDS)
KEYS = ["R@20", "tailR@20<20", "tailR@20<5"]
LOCKED_RUNS = [("krease_th", "overall"), ("krease_th", "tail"), ("ease", "overall"),
               ("bpr", "overall"), ("lightgcn", "overall")]
T = C.ROOT / "results" / "tables"


def tactic_pos():
    ds, att = C.data(), C.attack()
    order = {t: i for i, t in enumerate(att.tactic_order)}
    return np.array([min([order[x] for x in att.tactics(t) if x in order], default=-1) for t in ds.techs])


def directional(P, pos, alpha=0.0):
    W = np.where(pos[None, :] > pos[:, None], 1.0, alpha)
    W[pos < 0, :] = 1.0
    W[:, pos < 0] = 1.0
    Q = P * W
    s = Q.sum(1, keepdims=True)
    return np.divide(Q * P.sum(1, keepdims=True), s, out=np.zeros_like(Q), where=s > 0)


def reach(fold, P, rare):
    """share of hidden rare targets with any P mass from an observed item, pooled over the fold."""
    m = (fold.obs @ P) > 0
    tgt = (fold.hid > 0) & rare[None, :]
    return int((tgt & m).sum()), int(tgt.sum())


pos = tactic_pos()
per = {}          # name -> list of per-seed dicts of per-report arrays
reach_rows = []
for seed in SEEDS:
    for proto in ("P3", "P1"):
        s = C.split(proto, seed)
        freq = s.Xfit.sum(0)
        P = C.priors(s, ["th"])["th"]
        rare = freq < 20
        h, n = reach(s.test, P, rare)
        reach_rows.append({"protocol": proto, "seed": seed, "rare_targets": n, "reachable": h,
                           "share": h / n if n else float("nan")})
        if proto != "P3":
            continue
        for name, Pm in (("knowledge_only_th", P), ("knowledge_only_dir", directional(P, pos))):
            r = M.evaluate(s.test.obs @ Pm, s.test, freq, exclude_obs=True, ties="stable", per_report=True)
            per.setdefault(name, []).append(r["per_report"])
        rows_ref = r["rows"]
        for m, crit in LOCKED_RUNS:
            z = np.load(C.RUNS / "P3" / f"seed{seed}" / f"{m}__{crit}.npz")
            assert np.array_equal(z["excl/rows"], rows_ref)
            per.setdefault(f"{m}@{crit}", []).append({k: z[f"excl/{k}"] for k in KEYS})
    with open(C.AUDIT, "a") as f:
        f.write(json.dumps({"event": "analysis", "time": datetime.now(timezone.utc).isoformat(),
                            "protocol": "P3", "seed": seed, "name": "E12 knowledge-only scores and reachability",
                            "git": C.git_rev(), "git_dirty": C.git_dirty(), "post_hoc": True,
                            "text": "analysis of the P3 test fold, no model selection"}) + "\n")
    print(f"seed {seed} done", flush=True)

with open(T / "E12_P3_signal.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["model"] + [x for k in KEYS for x in (k, k + "_lo", k + "_hi")] + ["per_seed_tailR@20<20"])
    for name, L in per.items():
        row = [name]
        for k in KEYS:
            est, lo, hi = ST.bootstrap_ci([d[k] for d in L])
            row += [f"{est:.4f}", f"{lo:.4f}", f"{hi:.4f}"]
        row.append(" ".join(f"{np.nanmean(d['tailR@20<20']):.4f}" for d in L))
        w.writerow(row)
        print(name, row[1:4], row[4:7])

pairs = [("knowledge_only_th", "krease_th@tail"), ("knowledge_only_th", "krease_th@overall"),
         ("knowledge_only_dir", "krease_th@tail"), ("knowledge_only_dir", "bpr@overall"),
         ("knowledge_only_th", "bpr@overall")]
out = []
for k in KEYS[:2]:
    res = [(a, b, k, *ST.paired_bootstrap([d[k] for d in per[a]], [d[k] for d in per[b]])) for a, b in pairs]
    adj = ST.holm([r[-1] for r in res])
    for r, p in zip(res, adj):
        a, b, kk, est, lo, hi, praw = r
        seeds_pos = sum(np.nanmean(x[kk]) > np.nanmean(y[kk]) for x, y in zip(per[a], per[b]))
        out.append([a, b, kk, f"{est:+.4f}", f"{lo:+.4f}", f"{hi:+.4f}", f"{praw:.3f}", f"{p:.3f}",
                    f"{seeds_pos}/{len(SEEDS)}"])
        print(out[-1])
with open(T / "E12_P3_signal_pairs.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["a", "b", "metric", "diff", "lo", "hi", "p", "holm_p", "seeds_a_gt_b"])
    w.writerows(out)
with open(T / "E12_reach.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(reach_rows[0]))
    w.writeheader()
    w.writerows(reach_rows)
for proto in ("P3", "P1"):
    rr = [r for r in reach_rows if r["protocol"] == proto]
    print(proto, "reach", sum(r["reachable"] for r in rr) / sum(r["rare_targets"] for r in rr))
