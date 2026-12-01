"""Matched-ridge control (post hoc analysis, 11/20). For each protocol and seed, write
configs/selected/<P>/seed<s>/ease_mr.json from the LOCKED krease_th selection, with
lam_eff = lam + mu and the same gamma, for both criteria. No validation search. EASE(lam + mu)
is the first term of the identity B_KR(lam, mu) = B_EASE(lam + mu) + mu * (prior term)
(docs/derivation.md), so the comparison isolates the prior term. Test it with run_test.py.

usage. bin/py src/eval/make_ease_mr.py --protocol P1 --seeds 5 6 7 8 9
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.eval import common as C  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--protocol", required=True)
ap.add_argument("--seeds", type=int, nargs="+", required=True)
a = ap.parse_args()
for seed in a.seeds:
    src = C.LOCKED / a.protocol / f"seed{seed}" / "krease_th.json"
    kr = json.loads(src.read_text())
    sel = {c: {"lam": hp["lam"] + hp["mu"], "gamma": hp["gamma"]} for c, hp in kr["selected"].items()}
    out = {"protocol": a.protocol, "seed": seed, "model": "ease_mr", "selection_metric": kr["selection_metric"],
           "tail_loss": kr["tail_loss"], "selected": sel, "grid": [],
           "derived_from": {"file": str(src.relative_to(C.ROOT)), "sha256": C.sha256_file(src)},
           "note": "matched-ridge control, lam = lam + mu of locked krease_th, same gamma, no tuning (post hoc)",
           "git": C.git_rev()}
    dst = C.SELECTED / a.protocol / f"seed{seed}" / "ease_mr.json"
    C.jdump(out, dst)
    print(a.protocol, seed, sel)
