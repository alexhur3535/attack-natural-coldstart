"""Choose alpha of the KR-EASE cold-start extension on the P4 validation fold. Never touches test folds.

Pre-registered 11/19 from the dev-seed study (src/eval/p4_calib_dev.py, seeds 0 to 2), before any
run on P4_SEEDS. Primary form prop, secondary form scale.
  base    lam, mu, gamma of the P1 selection of krease_<prior> for the same seed and criterion
  alpha   prop {0.5, 1, 1.5, 2, 3, 4, 6, 8}, scale {1, 3, 10, 30, 100, 300, 1000, 3000}
  rule    maximise validation cold R@20 subject to validation all-target R@20 >= all-target R@20 of
          the same base model without the extension - 0.01 (ties to the smaller alpha)
Cold techniques are the ones with zero training frequency (the registry model uses the same test).

usage. bin/py src/eval/tune_p4_cold.py --seeds 10 11 12 13 14 --models krease_th@prop krease_th@scale
writes configs/selected/P4/seed<s>/<model>.json
"""
import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.eval import common as C  # noqa: E402
from src.eval import metrics as M  # noqa: E402
from src.models import linear as L  # noqa: E402
from src.models import registry  # noqa: E402

ALPHAS = {"prop": [0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0],
          "scale": [1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0]}

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, nargs="+", required=True)
ap.add_argument("--models", nargs="+", required=True)
a = ap.parse_args()

pnames = C.prior_names(a.models)
for seed in a.seeds:
    assert seed in C.DEV_SEEDS + C.P4_SEEDS, "P4 cold-start tuning uses dev seeds or P4_SEEDS"
    s = C.split("P4", seed)
    pri = C.priors(s, pnames)
    reg = registry.build(pri)
    freq = s.Xtr.sum(0)
    ctx = dict(seed=seed, device="/CPU:0", freq=freq)
    vall = dataclasses.replace(s.val, target_mask=None)

    def ev(model, hp):
        S = model.score(model.fit(s.Xtr, hp, ctx), s.val, ctx, hp)
        rc, ra = M.evaluate(S, s.val, freq), M.evaluate(S, vall, freq)
        return {"coldR@20": rc["R@20"], "coldR@50": rc["R@50"], "n_reports": rc["n_reports"],
                "allR@20": ra["R@20"], "all_tailR@20<20": ra["tailR@20<20"]}

    for mname in a.models:
        base_name, form = mname.split("@")
        t0 = time.time()
        bfile = C.SELECTED / "P1" / f"seed{seed}" / f"{base_name}.json"
        bsel = json.loads(bfile.read_text())["selected"]
        selected, grid = {}, {}
        for crit in ("overall", "tail"):
            hp0 = bsel[crit]
            ref = ev(reg[base_name], hp0)
            rows = [{"hp": {**hp0, "alpha": al}, "val": ev(reg[mname], {**hp0, "alpha": al})} for al in ALPHAS[form]]
            ok = [r for r in rows if r["val"]["allR@20"] >= ref["allR@20"] - C.TAIL_LOSS]
            pick = max(ok, key=lambda r: (r["val"]["coldR@20"], -r["hp"]["alpha"])) if ok else None
            selected[crit] = pick["hp"] if pick else {**hp0, "alpha": 0.0 if form == "prop" else 1.0}
            grid[crit] = {"reference_without_extension": ref, "rows": rows}
        out = {"protocol": "P4", "seed": seed, "model": mname, "selected": selected, "grid": grid,
               "base_config": str(bfile.relative_to(C.ROOT)), "base_sha256": C.sha256_file(bfile),
               "rule": "max val cold R@20 s.t. val all-target R@20 >= reference - 0.01, ties to smaller alpha",
               "tail_loss": C.TAIL_LOSS, "git": C.git_rev(), "seconds": round(time.time() - t0, 1)}
        C.jdump(out, C.SELECTED / "P4" / f"seed{seed}" / f"{mname}.json")
        print(f"P4 seed{seed} {mname:16s} " + "  ".join(
            f"{c} alpha={selected[c]['alpha']:g} val cold {next(r['val']['coldR@20'] for r in grid[c]['rows'] if r['hp'] == selected[c]) if selected[c]['alpha'] else float('nan'):.3f}"
            f" (ref {grid[c]['reference_without_extension']['coldR@20']:.3f})" for c in ("overall", "tail")), flush=True)
