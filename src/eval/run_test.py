"""The only entry point that evaluates test folds (handoff 6, 12.2).

1. Lock. The selected-config file is copied to data/locked/ with its sha256 the first
   time. Later runs must match the lock.
2. Refuse to re-run a (protocol, seed, model, criterion) already in the audit log
   unless --rerun-reason is given (logged, marked post_hoc).
3. Fit on Xfit, score the test fold, save per-report metrics, append to audit_log.jsonl.

P4 uses the configs selected on P1 for the same seed (no cold-specific tuning).

usage. bin/py src/eval/run_test.py --protocol P0 --seeds 5 6 7 8 9 --models ease tie_wals
"""
import argparse
import dataclasses
import json
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.eval import common as C  # noqa: E402
from src.eval import metrics as M  # noqa: E402
from src.models import registry  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--protocol", required=True, choices=["P0", "P1", "P2", "P3", "P3R", "P4"])
ap.add_argument("--seeds", type=int, nargs="+", required=True)
ap.add_argument("--models", nargs="+", required=True)
ap.add_argument("--criteria", nargs="+", default=["overall", "tail"])
ap.add_argument("--device", default="/GPU:0")
ap.add_argument("--rerun-reason", default=None)
ap.add_argument("--relock-reason", default=None,
                help="replace a lock whose selected config changed (post hoc). old lock moved to data/locked_superseded")
a = ap.parse_args()


def audited():
    if not C.AUDIT.exists():
        return set()
    out = set()
    for line in C.AUDIT.read_text().splitlines():
        if line.strip():
            e = json.loads(line)
            if e.get("event") == "test":
                out.add((e["protocol"], e["seed"], e["model"], e["criterion"]))
    return out


def lock(sel_proto, seed, mname):
    src = C.SELECTED / sel_proto / f"seed{seed}" / f"{mname}.json"
    if not src.exists():
        sys.exit(f"no selected config {src}. run tune.py first")
    dst = C.LOCKED / sel_proto / f"seed{seed}" / f"{mname}.json"
    h = C.sha256_file(src)
    if dst.exists():
        meta = json.loads((dst.with_suffix(".sha256.json")).read_text())
        if meta["sha256"] != h:
            if not a.relock_reason:
                sys.exit(f"selected config changed after lock. {src}")
            old = C.ROOT / "data" / "locked_superseded" / sel_proto / f"seed{seed}"
            old.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
            shutil.move(str(dst), str(old / f"{mname}.{stamp}.json"))
            shutil.move(str(dst.with_suffix(".sha256.json")), str(old / f"{mname}.{stamp}.sha256.json"))
            with open(C.AUDIT, "a") as f:
                f.write(json.dumps({"event": "relock", "time": datetime.now(timezone.utc).isoformat(),
                                    "protocol": sel_proto, "seed": seed, "model": mname, "old_sha256": meta["sha256"],
                                    "sha256": h, "post_hoc": True, "reason": a.relock_reason}) + "\n")
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        C.jdump({"sha256": h, "locked_at": datetime.now(timezone.utc).isoformat(), "git": C.git_rev()},
                dst.with_suffix(".sha256.json"))
        with open(C.AUDIT, "a") as f:
            f.write(json.dumps({"event": "lock", "time": datetime.now(timezone.utc).isoformat(),
                                "protocol": sel_proto, "seed": seed, "model": mname, "sha256": h}) + "\n")
    return json.loads(dst.read_text()), h


done = audited()
pnames = C.prior_names(a.models)
for seed in a.seeds:
    if seed not in C.TEST_SEEDS and not (a.protocol == "P4" and seed in C.P4_SEEDS):
        sys.exit(f"test runs use seeds {C.TEST_SEEDS} only (P4 also {C.P4_SEEDS})")
    s = C.split(a.protocol, seed)
    reg = registry.build(C.priors(s, pnames) if pnames else None)
    freq = s.Xfit.sum(0)
    ctx = dict(seed=seed, device=a.device, freq=freq)
    for mname in a.models:
        # P4 reuses the P1 selection, except the cold-start extensions (alpha chosen on P4 validation)
        sel_proto = "P1" if a.protocol == "P4" and "@" not in mname else a.protocol
        cfg, h = lock(sel_proto, seed, mname)
        model, cache = reg[mname], {}
        for crit in a.criteria:
            key = (a.protocol, seed, mname, crit)
            post_hoc = key in done
            if post_hoc and not a.rerun_reason:
                print(f"skip {key}. already tested (use --rerun-reason)")
                continue
            hp = cfg["selected"][crit]
            t0 = time.time()
            rk = registry.refit_key(hp)
            if rk not in cache:
                cache = {rk: model.fit(s.Xfit, hp, ctx)}
            S = model.score(cache[rk], s.test, ctx, hp, transductive=(a.protocol == "P0"))
            summary, per = {}, {}
            # top-50 lists with observed items removed (stable order), for E3 bins and E10 cases
            Sx = np.where(s.test.obs > 0, -np.inf, S)
            per["top50_excl"] = np.argsort(-Sx, axis=1, kind="stable")[:, :50].astype(np.int16)
            per["fold_rows"] = s.test.rows
            for excl, ties in C.eval_modes(a.protocol):
                tag = C.mode_tag(excl, ties)
                r = M.evaluate(S, s.test, freq, exclude_obs=excl, ties=ties, per_report=True)
                per.update({f"{tag}/{k}": v for k, v in r.pop("per_report").items()})
                per[f"{tag}/rows"] = r.pop("rows")
                summary[tag] = r
            if a.protocol == "P4":   # cost on all hidden targets (warm and cold), and cold items in the top 20
                fa = dataclasses.replace(s.test, target_mask=None)
                r = M.evaluate(S, fa, freq, per_report=True)
                per.update({f"all/{k}": v for k, v in r.pop("per_report").items()})
                per["all/rows"] = r.pop("rows")
                r["cold_in_top20"] = float(s.meta["cold"][per["top50_excl"][:, :20]].sum(1).mean())
                summary["all"] = r
            out = C.RUNS / a.protocol / f"seed{seed}" / f"{mname}__{crit}"
            out.parent.mkdir(parents=True, exist_ok=True)
            if post_hoc:   # keep the earlier run files next to the new ones
                arch = C.RUNS.parent / "runs_superseded" / a.protocol / f"seed{seed}"
                arch.mkdir(parents=True, exist_ok=True)
                stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
                for ext in (".npz", ".json"):
                    if Path(str(out) + ext).exists():
                        shutil.move(str(out) + ext, str(arch / f"{mname}__{crit}.{stamp}{ext}"))
            np.savez_compressed(str(out) + ".npz", **per)
            C.jdump({"protocol": a.protocol, "seed": seed, "model": mname, "criterion": crit, "hp": hp,
                     "summary": summary, "config_sha256": h}, str(out) + ".json")
            entry = {"event": "test", "time": datetime.now(timezone.utc).isoformat(), "protocol": a.protocol,
                     "seed": seed, "model": mname, "criterion": crit, "hp": hp, "config_sha256": h,
                     "git": C.git_rev(), "git_dirty": C.git_dirty(), "post_hoc": post_hoc,
                     "rerun_reason": a.rerun_reason, "summary": summary, "seconds": round(time.time() - t0, 1)}
            with open(C.AUDIT, "a") as f:
                f.write(json.dumps(entry, default=float) + "\n")
            main = summary[C.mode_tag(*C.eval_modes(a.protocol)[0])]
            print(f"{a.protocol} seed{seed} {mname:12s} {crit:7s} R@20 {main['R@20']:.3f} "
                  f"tail<20 {main['tailR@20<20']:.3f} hp={hp}", flush=True)
