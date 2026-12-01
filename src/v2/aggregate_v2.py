"""v2 test aggregation. Means over seeds 20-24 with seed-stratified report bootstrap CIs, and the pre-registered
families F1-F3 of results/v2/freeze_v2.json (paired bootstrap, Holm within each family and metric).

usage. bin/py src/v2/aggregate_v2.py  -> results/v2/tables/{main_<P>.csv, families.csv}
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.eval import stats as ST  # noqa: E402

RES = ROOT / "results" / "v2" / "test"
RUNS = ROOT / "results" / "v2" / "runs"
OUT = ROOT / "results" / "v2" / "tables"
SEEDS = (20, 21, 22, 23, 24)
COLS = ["R@20", "NDCG@20", "tailR@20<20", "tailR@20<5", "Cov@20", "cold_R@20", "coldonly_R@10"]


def arr(proto, seed, model, crit, key):
    f = RUNS / proto / f"seed{seed}" / f"{model}__{crit}.npz"
    if not f.exists():
        return None, None
    z = np.load(f)
    k = key.replace("<", "lt")
    if k not in z.files:
        return None, None
    rows = z["cold_rows"] if key.startswith("cold") else z["rows"]
    return z[k].astype(float), rows


def per_seed(proto, model, crit, key):
    out = []
    for s in SEEDS:
        a, r = arr(proto, s, model, crit, key)
        if a is None:
            return None
        out.append((a, r))
    return out


def main_tables():
    OUT.mkdir(parents=True, exist_ok=True)
    for proto in ("P1", "P2", "P4", "P6", "P5"):
        rows = []
        models = sorted({f.stem for f in (RES / proto).glob("seed*/*.json")}) if (RES / proto).exists() else []
        for m in models:
            crits = set()
            for s in SEEDS:
                f = RES / proto / f"seed{s}" / f"{m}.json"
                if f.exists():
                    crits |= set(json.loads(f.read_text())["test"])
            for c in sorted(crits):
                row = {"protocol": proto, "model": m, "criterion": c}
                js = [json.loads((RES / proto / f"seed{s}" / f"{m}.json").read_text())["test"].get(c, {})
                      for s in SEEDS if (RES / proto / f"seed{s}" / f"{m}.json").exists()]
                row["n_seeds"] = len(js)
                for k in COLS:
                    ps = per_seed(proto, m, c, k)
                    if ps is None:     # catalogue-level metric (Cov@20) or missing seeds. plain mean over seeds
                        x = [j[k] for j in js if k in j and j[k] == j[k]]
                        if x:
                            row[k] = round(float(np.mean(x)), 4)
                        continue
                    est, lo, hi = ST.bootstrap_ci([a for a, _ in ps])
                    row[k] = round(est, 4)
                    row[k + "_lo"], row[k + "_hi"] = round(lo, 4), round(hi, 4)
                rows.append(row)
        if rows:
            _write(OUT / f"main_{proto}.csv", rows)


def paired(proto, ma, ca, mb, cb, key):
    A, Bv = per_seed(proto, ma, ca, key), per_seed(proto, mb, cb, key)
    if A is None or Bv is None:
        return None
    for (a, ra), (b, rb) in zip(A, Bv):
        assert np.array_equal(ra, rb), (proto, ma, mb, key)
    return ST.paired_bootstrap([a for a, _ in A], [b for b, _ in Bv])


def families():
    spec = json.loads((ROOT / "results" / "v2" / "freeze_v2.json").read_text())["families"]
    out = []
    for fam, f in spec.items():
        for key in f["metrics"]:
            block = []
            for proto in f["protocols"]:
                if fam == "F3_calibration":
                    ca, cb = f["criterion_pair"]
                    for m in f["models"]:
                        r = paired(proto, m, ca, m, cb, key)
                        if r:
                            block.append(dict(family=fam, protocol=proto, metric=key, a=f"{m}[{ca}]", b=f"{m}[{cb}]",
                                              diff=r[0], lo=r[1], hi=r[2], p=r[3]))
                else:
                    for ma, mb in f["pairs"]:
                        r = paired(proto, ma, f["criterion"], mb, f["criterion"], key)
                        if r:
                            block.append(dict(family=fam, protocol=proto, metric=key, a=ma, b=mb, diff=r[0],
                                              lo=r[1], hi=r[2], p=r[3]))
            if block:
                adj = ST.holm([b["p"] for b in block])
                for b, q in zip(block, adj):
                    b["p_holm"] = q
                    for k in ("diff", "lo", "hi"):
                        b[k] = round(b[k], 4)
                    b["p"], b["p_holm"] = round(b["p"], 4), round(q, 4)
                out += block
    _write(OUT / "families.csv", out)


def _write(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, keys)
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main_tables()
    families()
    print("written", sorted(p.name for p in OUT.glob("*.csv")))
