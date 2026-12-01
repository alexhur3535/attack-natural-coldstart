"""E6 second part. Test reports split by whether one of their URLs is cited by an ATT&CK
'uses' relationship (the relations the leaky usage prior is built from). Per group, mean
R@20 and rare R@20 with seed-stratified bootstrap CIs, and paired differences for the
given model pairs (a minus b, same reports). Holm over all pair x group x metric tests.

usage. bin/py src/eval/e6_urlsplit.py --protocol P1 --criterion overall \
          --models ease krease_th krease_th+use krease_th+useleak \
          --pairs krease_th+useleak:krease_th+use krease_useleak:krease_use \
          --out results/tables/E6_P1_urlsplit_overall
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.eval import common as C  # noqa: E402
from src.eval import stats as ST  # noqa: E402

METRICS = ["R@20", "tailR@20<20"]

ap = argparse.ArgumentParser()
ap.add_argument("--protocol", required=True)
ap.add_argument("--criterion", default="overall")
ap.add_argument("--models", nargs="+", required=True)
ap.add_argument("--pairs", nargs="*", default=[])
ap.add_argument("--seeds", type=int, nargs="+", default=list(C.TEST_SEEDS))
ap.add_argument("--out", required=True)
a = ap.parse_args()

ds = C.data()
_, rels = C.base_mats()
use_urls = set().union(*[u for _, _, u in rels])
shared = np.array([bool(u & use_urls) for u in ds.urls])
mode = C.mode_tag(*C.eval_modes(a.protocol)[0])
GROUPS = {"shared": True, "not_shared": False}


def load(model):
    """per group -> metric -> list over seeds of per-report arrays, and the rows per seed"""
    out = {g: {m: [] for m in METRICS} for g in GROUPS}
    rows_all = []
    for s in a.seeds:
        z = np.load(C.RUNS / a.protocol / f"seed{s}" / f"{model}__{a.criterion}.npz")
        rows = z[f"{mode}/rows"]
        rows_all.append(rows)
        for g, flag in GROUPS.items():
            sel = shared[rows] == flag
            for m in METRICS:
                out[g][m].append(z[f"{mode}/{m}"][sel])
    return out, rows_all


data = {m: load(m) for m in dict.fromkeys(a.models + [x for p in a.pairs for x in p.split(":")])}
table = []
first_rows = data[a.models[0]][1]
for g, flag in GROUPS.items():
    n = np.mean([int((shared[r] == flag).sum()) for r in first_rows])
    n_tail = np.mean([int(np.isfinite(x).sum()) for x in data[a.models[0]][0][g]["tailR@20<20"]])
    for model in a.models:
        per, rows = data[model]
        for r1, r2 in zip(rows, first_rows):
            assert np.array_equal(r1, r2), "reports differ between models"
        row = {"kind": "model", "model": model, "group": g, "n_reports_per_seed": n,
               "n_tail_reports_per_seed": n_tail}
        for m in METRICS:
            row[m], row[m + "_lo"], row[m + "_hi"] = ST.bootstrap_ci(per[g][m])
        table.append(row)
comps = []
for p in a.pairs:
    ma, mb = p.split(":")
    for g in GROUPS:
        row = {"kind": "pair", "model": f"{ma} - {mb}", "group": g}
        for m in METRICS:
            d, lo, hi, pv = ST.paired_bootstrap(data[ma][0][g][m], data[mb][0][g][m])
            row[f"d_{m}"], row[f"d_{m}_lo"], row[f"d_{m}_hi"], row[f"p_{m}"] = d, lo, hi, pv
            comps.append((len(table), f"p_{m}"))
        table.append(row)
if comps:
    adj = ST.holm([table[i][k] for i, k in comps])
    for (i, k), q in zip(comps, adj):
        table[i][k.replace("p_", "pholm_")] = q

out = Path(a.out)
out.parent.mkdir(parents=True, exist_ok=True)
keys = list(dict.fromkeys(k for r in table for k in r))
with open(str(out) + ".csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=keys)
    w.writeheader()
    for r in table:
        w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})
print(f"{a.protocol} {a.criterion} mode={mode} share of all reports with a uses-relation URL "
      f"{shared.mean():.3f}")
for r in table:
    if r["kind"] == "model":
        print(f"  {r['model']:20s} {r['group']:10s} n {r['n_reports_per_seed']:6.1f} (tail {r['n_tail_reports_per_seed']:5.1f}) "
              f"R@20 {r['R@20']:.3f} tail {r['tailR@20<20']:.3f}")
    else:
        print(f"  {r['model']:40s} {r['group']:10s} dR@20 {r['d_R@20']:+.3f} [{r['d_R@20_lo']:+.3f},{r['d_R@20_hi']:+.3f}] "
              f"pHolm {r['pholm_R@20']:.3f} dTail {r['d_tailR@20<20']:+.3f} [{r['d_tailR@20<20_lo']:+.3f},"
              f"{r['d_tailR@20<20_hi']:+.3f}] pHolm {r['pholm_tailR@20<20']:.3f}")
print("wrote", str(out) + ".csv")
