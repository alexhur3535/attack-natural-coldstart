"""E8. Sensitivity of KR-EASE (prior th) to mu and gamma on the test folds, and the same
gamma sweep for EASE (mu = 0, popularity penalty only). This is an analysis of locked
models, not a selection step. lam is the per-seed locked overall choice of krease_th.
Every seed is logged in results/audit_log.jsonl as event 'sensitivity'.

usage. bin/py src/eval/e8_sweep.py --protocol P1 --out results/tables/E8_P1_sweep
"""
import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.eval import common as C  # noqa: E402
from src.eval import metrics as M  # noqa: E402
from src.models import registry  # noqa: E402

MUS = [0.0, 10.0, 50.0, 100.0, 200.0, 500.0, 1000.0, 2000.0]
GAMMAS = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5]

ap = argparse.ArgumentParser()
ap.add_argument("--protocol", default="P1")
ap.add_argument("--prior", default="th")
ap.add_argument("--seeds", type=int, nargs="+", default=list(C.TEST_SEEDS))
ap.add_argument("--out", required=True)
a = ap.parse_args()

mname = f"krease_{a.prior}"
excl, ties = C.eval_modes(a.protocol)[0]
res = []   # (seed, lam, mu, gamma, R@20, tail)
for seed in a.seeds:
    lockf = C.LOCKED / a.protocol / f"seed{seed}" / f"{mname}.json"
    lam = json.loads(lockf.read_text())["selected"]["overall"]["lam"]
    s = C.split(a.protocol, seed)
    model = registry.build(C.priors(s, [a.prior]))[mname]
    freq = s.Xfit.sum(0)
    ctx = dict(seed=seed, freq=freq)
    for mu in MUS:
        B = model.fit(s.Xfit, {"lam": lam, "mu": mu}, ctx)
        for g in GAMMAS:
            hp = {"lam": lam, "mu": mu, "gamma": g}
            S = model.score(B, s.test, ctx, hp)
            r = M.evaluate(S, s.test, freq, exclude_obs=excl, ties=ties)
            res.append({"seed": seed, "lam": lam, "mu": mu, "gamma": g, "R@20": r["R@20"],
                        "tailR@20<20": r["tailR@20<20"], "tailR@20<5": r["tailR@20<5"],
                        "Cov@20": r["Cov@20"], "AvgPop@20": r["AvgPop@20"]})
    with open(C.AUDIT, "a") as f:
        f.write(json.dumps({"event": "sensitivity", "time": datetime.now(timezone.utc).isoformat(),
                            "protocol": a.protocol, "seed": seed, "model": mname, "lam": lam,
                            "mu": MUS, "gamma": GAMMAS, "git": C.git_rev(), "git_dirty": C.git_dirty(),
                            "text": "E8 sensitivity sweep on the test fold of locked models, not used for selection"}) + "\n")
    print(f"seed {seed} lam {lam:g} done", flush=True)

out = Path(a.out)
out.parent.mkdir(parents=True, exist_ok=True)
keys = ["R@20", "tailR@20<20", "tailR@20<5", "Cov@20", "AvgPop@20"]
with open(str(out) + "_per_seed.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(res[0]))
    w.writeheader()
    for r in res:
        w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})
with open(str(out) + ".csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["mu", "gamma"] + [x for k in keys for x in (k, k + "_sd")])
    for mu in MUS:
        for g in GAMMAS:
            sub = [r for r in res if r["mu"] == mu and r["gamma"] == g]
            row = [mu, g]
            for k in keys:
                v = np.array([r[k] for r in sub])
                row += [f"{v.mean():.4f}", f"{v.std(ddof=1):.4f}"]
            w.writerow(row)
            print(f"mu {mu:6g} gamma {g:4g} R@20 {row[2]} tail {row[4]}")
print("wrote", str(out) + ".csv")
