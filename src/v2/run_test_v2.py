"""v2 test entry point (seeds 20-24 only). Nothing else evaluates v2 test folds.

1. Freeze check. The latest `freeze_v2` event in results/v2/audit_log.jsonl lists the sha256 of every file the
   runs depend on, the models per protocol and the seeds. A run refuses to start if a hash differs, unless
   --code-change-reason is given (logged, the run is marked post_hoc).
2. A (protocol, seed, model) already in the audit log is refused unless --rerun-reason is given (post_hoc).
3. dev.run in test mode. Selection on the validation fold exactly as in dev, fit on Xfit, score the test fold,
   per-report arrays to results/v2/runs/, one `test_v2` event per run.

usage. bin/py src/v2/run_test_v2.py --protocol P1 --seeds 20 21 --models ease rp3b
       bin/py src/v2/run_test_v2.py --freeze   (writes the freeze event, once, before any test run)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.eval import common as C  # noqa: E402
from src.v2 import dev as D  # noqa: E402

AUDIT = ROOT / "results" / "v2" / "audit_log.jsonl"
TEST_SEEDS = (20, 21, 22, 23, 24)
CODE = ["src/v2/dev.py", "src/v2/kplae.py", "src/v2/baselines.py", "src/v2/protocols_v2.py", "src/v2/attrib.py",
        "src/v2/kd.py", "src/v2/run_test_v2.py", "src/eval/metrics.py", "src/eval/protocols.py",
        "src/eval/common.py", "src/models/linear.py", "src/models/neural.py", "src/models/registry.py",
        "src/knowledge/matrices.py", "tests/test_v2.py", "src/v2/aggregate_v2.py", "src/eval/stats.py",
        "src/v2/run_all_test.sh"]
FREEZE_SPEC = ROOT / "results" / "v2" / "freeze_v2.json"


def sha(p):
    return hashlib.sha256((ROOT / p).read_bytes()).hexdigest()


def events():
    if not AUDIT.exists():
        return []
    return [json.loads(x) for x in AUDIT.read_text().splitlines() if x.strip()]


def append(e):
    e = {"time": datetime.now(timezone.utc).isoformat(), "git": C.git_rev(), **e}
    AUDIT.parent.mkdir(parents=True, exist_ok=True)
    import fcntl
    with open(AUDIT, "a") as fh:     # several chains append at once
        fcntl.flock(fh, fcntl.LOCK_EX)
        fh.write(json.dumps(e, ensure_ascii=False) + "\n")
        fh.flush()
        fcntl.flock(fh, fcntl.LOCK_UN)


def freeze():
    if any(e["event"] == "freeze_v2" for e in events()):
        sys.exit("freeze_v2 already recorded. a later change needs a new, post hoc freeze event")
    spec = json.loads(FREEZE_SPEC.read_text())
    append({"event": "freeze_v2", "spec_file": str(FREEZE_SPEC.relative_to(ROOT)), "spec_sha256": sha(
        FREEZE_SPEC.relative_to(ROOT)), "code_sha256": {p: sha(p) for p in CODE}, "seeds": list(TEST_SEEDS),
        "models": spec["models"], "text": spec["summary"]})
    print("freeze_v2 written")


def check(proto, models, code_reason):
    fz = [e for e in events() if e["event"] == "freeze_v2"]
    if not fz:
        sys.exit("no freeze_v2 event. run --freeze first")
    fz = fz[-1]
    bad = [p for p, h in fz["code_sha256"].items() if sha(p) != h]
    if bad and not code_reason:
        sys.exit(f"code changed since the freeze. {bad}. pass --code-change-reason (post hoc)")
    allowed = set(fz["models"].get(proto, []))
    extra = [m for m in models if m not in allowed]
    if extra:
        sys.exit(f"not in the frozen model list of {proto}. {extra}")
    return bad


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--protocol", choices=["P1", "P2", "P4", "P5", "P6"])
    ap.add_argument("--seeds", type=int, nargs="+", default=list(TEST_SEEDS))
    ap.add_argument("--models", nargs="+")
    ap.add_argument("--device", default="/CPU:0")
    ap.add_argument("--rerun-reason", default=None)
    ap.add_argument("--code-change-reason", default=None)
    a = ap.parse_args()
    if a.freeze:
        freeze()
        sys.exit(0)
    assert set(a.seeds) <= set(TEST_SEEDS), "test seeds are 20-24"
    changed = check(a.protocol, a.models, a.code_change_reason)
    D.DEVICE[0] = a.device
    D.MODE.update({"name": "test", "seeds": TEST_SEEDS, "out": ROOT / "results" / "v2" / "test"})
    done = {(e["protocol"], e["seed"], e["model"]) for e in events() if e["event"] == "test_v2"}
    for seed in a.seeds:
        for m in a.models:
            if (a.protocol, seed, m) in done and not a.rerun_reason:
                print(f"skip {a.protocol} s{seed} {m}. already in the audit log", flush=True)
                continue
            o = D.run(a.protocol, seed, m)
            post_hoc = bool(a.rerun_reason or changed)
            append({"event": "test_v2", "protocol": a.protocol, "seed": seed, "model": m, "post_hoc": post_hoc,
                    "rerun_reason": a.rerun_reason, "code_change_reason": a.code_change_reason,
                    "selected": o["selected"], "seconds": o["seconds"],
                    "test": {c: {k: v[k] for k in ("R@20", "tailR@20<20", "cold_R@20", "coldonly_R@10") if k in v}
                             for c, v in o["test"].items()}})
            t = o["test"]
            line = " ".join(f"{c}:R20={v['R@20']:.3f}/rare={v['tailR@20<20']:.3f}"
                            + (f"/cold={v['cold_R@20']:.3f}/co={v['coldonly_R@10']:.3f}" if "cold_R@20" in v else "")
                            for c, v in t.items())
            print(f"{a.protocol} s{seed} {m:15s} {o['n_cfg']:3d}cfg {o['seconds']:7.1f}s {line}", flush=True)
