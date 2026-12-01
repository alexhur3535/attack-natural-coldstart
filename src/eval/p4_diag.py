"""P4 diagnostic (post hoc, after the first P4 test runs). Compares cold-target recall of
locked models with the expected recall of a uniformly random ranking, and measures how
KR-EASE ranks cold items among cold candidates only. No selection, no new configs.

usage. bin/py src/eval/p4_diag.py --models krease_th krease_txt --out results/tables/P4_diag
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
from src.models import registry  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--models", nargs="+", required=True)
ap.add_argument("--criterion", default="overall")
ap.add_argument("--seeds", type=int, nargs="+", default=list(C.TEST_SEEDS))
ap.add_argument("--out", required=True)
a = ap.parse_args()

rows = []
for seed in a.seeds:
    s = C.split("P4", seed)
    cold = s.meta["cold"]
    cmask = np.zeros(s.Xfit.shape[1], bool)
    cmask[cold] = True
    obs, hid = s.test.obs > 0, (s.test.hid > 0) & cmask[None, :]
    v = hid.sum(1) > 0
    obs, hid = obs[v], hid[v]
    nh = hid.sum(1)
    ncand = (~obs).sum(1)
    ncold_cand = (cmask[None, :] & ~obs).sum(1)
    base = {"seed": seed, "n_cold_items": int(cmask.sum()), "n_reports": int(v.sum()),
            "cold_targets_per_report": float(nh.mean())}
    rand = {f"R@{k}": float(np.mean(np.minimum(k, ncand) / ncand)) for k in (20, 50)}
    rand.update({f"coldR@{k}": float(np.mean(np.minimum(k, ncold_cand) / ncold_cand)) for k in (5, 10)})
    rows.append({**base, "model": "random (expected)", **rand, "cold_share_top20": float(np.mean(ncold_cand / ncand) * 20)})
    pnames = C.prior_names(a.models)
    reg = registry.build(C.priors(s, pnames) if pnames else None)
    freq = s.Xfit.sum(0)
    ctx = dict(seed=seed, device="/CPU:0", freq=freq)
    for m in a.models:
        hp = json.loads((C.LOCKED / "P1" / f"seed{seed}" / f"{m}.json").read_text())["selected"][a.criterion]
        model = reg[m]
        S = model.score(model.fit(s.Xfit, hp, ctx), s.test, ctx, hp)[v]
        S = np.where(obs, -np.inf, S)
        order = np.argsort(-S, axis=1, kind="stable")
        r = {}
        for k in (20, 50):
            top = np.zeros_like(obs)
            np.put_along_axis(top, order[:, :k], True, axis=1)
            r[f"R@{k}"] = float(np.mean((top & hid).sum(1) / nh))
            if k == 20:
                r["cold_share_top20"] = float(np.mean((top & cmask[None, :]).sum(1)))
        Sc = np.where(cmask[None, :] & ~obs, S, -np.inf)
        oc = np.argsort(-Sc, axis=1, kind="stable")
        for k in (5, 10):
            top = np.zeros_like(obs)
            np.put_along_axis(top, oc[:, :k], True, axis=1)
            r[f"coldR@{k}"] = float(np.mean((top & hid).sum(1) / nh))
        rows.append({**base, "model": m, **r})
    with open(C.AUDIT, "a") as f:
        f.write(json.dumps({"event": "diagnostic", "time": datetime.now(timezone.utc).isoformat(),
                            "protocol": "P4", "seed": seed, "models": a.models, "post_hoc": True,
                            "git": C.git_rev(), "git_dirty": C.git_dirty(),
                            "text": "P4 diagnostic after first P4 tests. cold recall vs random ranking and "
                                    "ranking among cold candidates only. locked P1 configs, no selection"}) + "\n")

out = Path(a.out)
out.parent.mkdir(parents=True, exist_ok=True)
keys = list(dict.fromkeys(k for r in rows for k in r))
with open(str(out) + "_per_seed.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=keys)
    w.writeheader()
    for r in rows:
        w.writerow({k: (f"{x:.4f}" if isinstance(x, float) else x) for k, x in r.items()})
print("seed-mean (n cold items", np.mean([r["n_cold_items"] for r in rows]), ")")
for m in ["random (expected)"] + a.models:
    sub = [r for r in rows if r["model"] == m]
    print(f"  {m:20s} " + " ".join(f"{k} {np.mean([r[k] for r in sub]):.3f}"
                                    for k in ("R@20", "R@50", "coldR@5", "coldR@10", "cold_share_top20")))
print("wrote", str(out) + "_per_seed.csv")
