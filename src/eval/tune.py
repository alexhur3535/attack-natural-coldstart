"""Validation-set tuning. Never touches test folds.

usage. bin/py src/eval/tune.py --protocol P1 --seeds 5 6 --models ease krease_th [--device /GPU:0]
writes configs/selected/<P>/seed<s>/<model>.json

--extend keeps the validation rows already in that file for configs still in the grid and
evaluates only the new ones (used after widening a grid, before any test of the model).
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.eval import common as C  # noqa: E402
from src.eval import metrics as M  # noqa: E402
from src.models import registry  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--protocol", required=True, choices=["P0", "P1", "P2", "P3", "P3R"])
ap.add_argument("--seeds", type=int, nargs="+", required=True)
ap.add_argument("--models", nargs="+", required=True)
ap.add_argument("--device", default="/GPU:0")
ap.add_argument("--extend", action="store_true")
a = ap.parse_args()

pnames = C.prior_names(a.models)
for seed in a.seeds:
    assert seed in C.DEV_SEEDS + C.TEST_SEEDS or (a.protocol == "P1" and seed in C.P4_SEEDS)
    s = C.split(a.protocol, seed)
    reg = registry.build(C.priors(s, pnames) if pnames else None, protocol=a.protocol)
    freq = s.Xtr.sum(0)
    ctx = dict(seed=seed, device=a.device, freq=freq)
    excl, ties = C.eval_modes(a.protocol)[0]
    for mname in a.models:
        model, rows, cache, t0 = reg[mname], [], {}, time.time()
        if mname.startswith("fusion_"):   # lam fixed to the validation-selected EASE lam (same protocol, seed)
            ease_sel = json.loads((C.SELECTED / a.protocol / f"seed{seed}" / "ease.json").read_text())
            lam = ease_sel["selected"]["overall"]["lam"]
            model.grid = [{"lam": lam, **g} for g in model.grid if "lam" not in g] or model.grid
        dst = C.SELECTED / a.protocol / f"seed{seed}" / f"{mname}.json"
        old, history = {}, []
        if a.extend:
            prev = json.loads(dst.read_text())
            old = {json.dumps(r["hp"], sort_keys=True): r for r in prev["grid"]}
            history = prev.get("extended", []) + [{"git": prev["git"], "n_cfg": len(prev["grid"]),
                                                   "seconds": prev["seconds"]}]
        n_new = 0
        for hp in model.grid:
            hk = json.dumps(hp, sort_keys=True)
            if hk in old:
                rows.append(old[hk])
                continue
            n_new += 1
            key = registry.refit_key(hp)
            if key not in cache:
                cache = {key: model.fit(s.Xtr, hp, ctx)}   # keep one state (grid ordered by gamma last)
            S = model.score(cache[key], s.val, ctx, hp, transductive=(a.protocol == "P0"))
            r = M.evaluate(S, s.val, freq, exclude_obs=excl, ties=ties)
            rows.append({"hp": hp, "val": {k: r[k] for k in r if not k.startswith("per_")}})
        sel = C.select(rows)
        out = {"protocol": a.protocol, "seed": seed, "model": mname, "selection_metric":
               C.mode_tag(excl, ties), "tail_loss": C.TAIL_LOSS, "selected": sel, "grid": rows,
               "n_val_reports": rows[0]["val"]["n_reports"], "git": C.git_rev(),
               "seconds": round(time.time() - t0, 1)}
        if a.extend:
            out["extended"] = history
            out["n_new"] = n_new
        C.jdump(out, dst)
        b = max(rows, key=lambda r: r["val"]["R@20"])
        print(f"{a.protocol} seed{seed} {mname:12s} {len(rows):3d} cfg {out['seconds']:7.1f}s "
              f"best val R@20 {b['val']['R@20']:.3f} overall={sel['overall']} tail={sel['tail']}", flush=True)
