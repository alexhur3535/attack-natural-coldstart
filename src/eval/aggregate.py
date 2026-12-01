"""Aggregate test runs into a table with seed-stratified bootstrap CIs and paired
comparisons against a reference model (Holm-corrected within the table).

usage. bin/py src/eval/aggregate.py --protocol P0 --models pop iknn ease tie_wals wmf bpr \
          --criterion overall --ref ease --mode tie --out results/tables/E1_P0
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.eval import common as C  # noqa: E402
from src.eval import stats as ST  # noqa: E402

METRICS = ["R@10", "R@20", "R@50", "NDCG@20", "tailR@20<20", "tailR@20<5"]

ap = argparse.ArgumentParser()
ap.add_argument("--protocol", required=True)
ap.add_argument("--models", nargs="+", required=True)
ap.add_argument("--criterion", default="overall")
ap.add_argument("--criteria", nargs="*", default=None, help="per-model criterion, same length as --models")
ap.add_argument("--ref", default=None)
ap.add_argument("--mode", default=None, help="tie or excl (default. selection mode of the protocol)")
ap.add_argument("--seeds", type=int, nargs="+", default=list(C.TEST_SEEDS))
ap.add_argument("--out", required=True)
a = ap.parse_args()

mode = a.mode or C.mode_tag(*C.eval_modes(a.protocol)[0])
crits = a.criteria or [a.criterion] * len(a.models)


def load(model, crit):
    per, js = {m: [] for m in METRICS}, []
    rows = []
    for s in a.seeds:
        base = C.RUNS / a.protocol / f"seed{s}" / f"{model}__{crit}"
        z = np.load(str(base) + ".npz")
        for m in METRICS:
            per[m].append(z[f"{mode}/{m}"])
        rows.append(z[f"{mode}/rows"])
        js.append(__import__("json").loads(Path(str(base) + ".json").read_text()))
    return per, rows, js


data = {f"{m}|{c}": load(m, c) for m, c in zip(a.models, crits)}
ref_key = None
if a.ref:
    ref_key = next(k for k in data if k.split("|")[0] == a.ref)

table, comps = [], []
for key, (per, rows, js) in data.items():
    row = {"model": key.split("|")[0], "criterion": key.split("|")[1], "mode": mode,
           "n_reports_per_seed": int(np.mean([len(r) for r in rows]))}
    for m in METRICS:
        est, lo, hi = ST.bootstrap_ci(per[m])
        row[m], row[m + "_lo"], row[m + "_hi"] = est, lo, hi
    row["Cov@20"] = np.mean([j["summary"][mode]["Cov@20"] for j in js])
    row["AvgPop@20"] = np.mean([j["summary"][mode]["AvgPop@20"] for j in js])
    if ref_key and key != ref_key:
        rper, rrows, _ = data[ref_key]
        for r1, r2 in zip(rows, rrows):
            assert np.array_equal(r1, r2), "reports differ between models"
        for m in ("R@20", "tailR@20<20"):
            d, lo, hi, p = ST.paired_bootstrap(per[m], rper[m])
            row[f"d_{m}"], row[f"d_{m}_lo"], row[f"d_{m}_hi"], row[f"p_{m}"] = d, lo, hi, p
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

print(f"{a.protocol} mode={mode} seeds={a.seeds} ref={a.ref}")
for r in table:
    s = f"  {r['model']:12s} {r['criterion']:7s}"
    for m in ("R@10", "R@20", "R@50", "NDCG@20", "tailR@20<20"):
        s += f" {m} {r[m]:.3f} [{r[m + '_lo']:.3f},{r[m + '_hi']:.3f}]"
    s += f" Cov {r['Cov@20']:.3f}"
    if "d_R@20" in r:
        s += f" | dR@20 {r['d_R@20']:+.3f} pHolm {r['pholm_R@20']:.3f} dTail {r['d_tailR@20<20']:+.3f} pHolm {r['pholm_tailR@20<20']:.3f}"
    print(s)
print("wrote", str(out) + ".csv")
