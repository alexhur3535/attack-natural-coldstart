"""Runner for the v2 neural baselines (src/v2/neural_v2.py). Uses dev.run unchanged, the new models are added to
dev.spec and dev._score through install(), so no frozen v2 file changes.

  dev   seeds 0-2 (design of the grids), results/v2/dev
  test  seeds 20-24 after the `freeze_v2b` event, results/v2/test, one `test_v2b` event per run in
        results/v2/audit_log.jsonl (post_hoc_addition true, the closed-form test results were already known)

Protocol handling (fixed before the test, results/v2/freeze_v2b.json)
  lightgcn, flowcf, multvae_pia  tuned on P1 and P2. P4, P6 and P5 reuse the distinct P1 overall and tail choices of
                                 the same seed (as the frozen Mult-VAE), the cold criterion picks among them
  alpharec                       full grid on every protocol (its text input is the cold-transfer path), P5 cold is
                                 the P4 cold choice as for every model
  multvae_pia                    Mult-VAE part fixed at the frozen Mult-VAE overall choice of the same seed (P1, P2 for
                                 P2), only lambda searched

usage. bin/py src/v2/run_neural_v2.py --mode dev --protocol P1 --seeds 0 --models flowcf --device /GPU:0
       bin/py src/v2/run_neural_v2.py --freeze         (writes freeze_v2b once, before any test run)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.models import linear as L  # noqa: E402
from src.models import neural as N  # noqa: E402
from src.v2 import dev as D  # noqa: E402
from src.v2 import neural_v2 as NV  # noqa: E402
from src.v2 import run_test_v2 as RT  # noqa: E402

CTX = {"proto": None}
FREEZE_SPEC = ROOT / "results" / "v2" / "freeze_v2b.json"
CODE = RT.CODE + ["src/v2/neural_v2.py", "src/v2/run_neural_v2.py", "src/v2/run_all_neural.sh", "src/v2/aggregate_v2b.py"]
REUSE_P1 = ("lightgcn", "flowcf", "multvae_pia")
COLD = ("P4", "P5", "P6")

LGCN_GRID = D.grid(layers=[2, 3, 4], reg=[1e-4, 1e-3, 1e-2], epochs=[600, 1200])     # v1 grid
FLOW_GRID = D.grid(n_steps=[5, 9, 20], s_steps=[2], epochs=[1000, 2000, 4000])
PIA_LAM = [0.03, 0.1, 0.3, 1.0, 3.0]
ALPHA_GRID = D.grid(tau=[0.15, 0.2, 0.3], epochs=[200, 400, 800])


def _fit_lightgcn(X, hp):
    """v1 LightGCN, the shorter grid epochs taken as snapshots of the longest run (neural_v2.fit_lightgcn_snaps)."""
    key = NV._xkey(X, D.SEED[0], m="lightgcn", layers=hp["layers"], reg=hp["reg"])
    if key not in NV._CACHE:
        eps = tuple(sorted({g["epochs"] for g in LGCN_GRID}))
        NV._remember(key, NV.fit_lightgcn_snaps(X, epochs=eps, layers=hp["layers"], reg=hp["reg"], seed=D.SEED[0],
                                                device=D.DEVICE[0]))
    return NV._CACHE[key][hp["epochs"]]


def _fit_flowcf(X, hp):
    key = NV._xkey(X, D.SEED[0], m="flowcf", n_steps=hp["n_steps"])
    if key not in NV._CACHE:
        eps = tuple(sorted({g["epochs"] for g in FLOW_GRID}))
        NV._remember(key, NV.fit_flowcf(X, n_steps=hp["n_steps"], epochs=eps, seed=D.SEED[0], device=D.DEVICE[0]))
    st = NV._CACHE[key]
    return {"W": st["snaps"][hp["epochs"]], "n_steps": st["n_steps"], "temb": st["temb"], "nl": st["nl"]}


def _fit_pia(X, hp):
    key = NV._xkey(X, D.SEED[0], m="pia", **hp)
    if key not in NV._CACHE:
        NV._remember(key, NV.fit_multvae_pia(X, latent=hp["latent"], beta=hp["beta"], epochs=hp["epochs"],
                                             lam=hp["lam"], seed=D.SEED[0], device=D.DEVICE[0]))
    return NV._CACHE[key]


def _fit_alpharec(X, hp):
    key = NV._xkey(X, D.SEED[0], m="alpharec", tau=hp["tau"])
    if key not in NV._CACHE:
        eps = tuple(sorted({g["epochs"] for g in ALPHA_GRID}))
        NV._remember(key, NV.fit_alpharec(X, D.bge().astype(np.float32), tau=hp["tau"], epochs=eps, seed=D.SEED[0],
                                          device=D.DEVICE[0]))
    st = NV._CACHE[key]
    return {**{k: v for k, v in st.items() if k != "snaps"}, "snap": st["snaps"][hp["epochs"]]}


FITS = {"lightgcn": _fit_lightgcn, "flowcf": _fit_flowcf, "multvae_pia": _fit_pia, "alpharec": _fit_alpharec}


def _raw(name, B, obs, hp):
    if name == "lightgcn":
        return N.foldin_lightgcn(B, obs) @ B["I"].T
    if name == "flowcf":
        return NV.score_flowcf(B, obs, hp["s_steps"])
    if name == "multvae_pia":
        return N.score_multvae(B, obs)
    return NV.score_alpharec(B, obs)


def new_spec(name):
    proto, seed = CTX["proto"], D.SEED[0]
    if name in REUSE_P1 and proto in COLD:
        g = []
        for c in ("overall", "tail"):
            h = D._selected("P1", seed, name, c)
            if h not in g:
                g.append(h)
        return g, FITS[name]
    if name == "lightgcn":
        return LGCN_GRID, FITS[name]
    if name == "flowcf":
        return FLOW_GRID, FITS[name]
    if name == "multvae_pia":
        base = D._selected("P2" if proto == "P2" else "P1", seed, "multvae")
        return [{**base, "lam": lam} for lam in PIA_LAM], FITS[name]
    if name == "alpharec":
        return ALPHA_GRID, FITS[name]
    raise KeyError(name)


def install():
    spec0, score0 = D.spec, D._score

    def spec(name):
        return new_spec(name) if name in NV.NEW else spec0(name)

    def _score(name, B, obs, freq, hp):
        if name in NV.NEW:     # same treatment as the frozen Mult-VAE. row z-score, rounded (ties stay ties)
            return np.round(L.zscore_rows(np.asarray(_raw(name, B, obs, hp), dtype=np.float64)), D.TIE_DECIMALS)
        return score0(name, B, obs, freq, hp)
    D.spec, D._score = spec, _score


def sha(p):
    return hashlib.sha256((ROOT / p).read_bytes()).hexdigest()


def freeze():
    if any(e["event"] == "freeze_v2b" for e in RT.events()):
        sys.exit("freeze_v2b already recorded")
    spec = json.loads(FREEZE_SPEC.read_text())
    RT.append({"event": "freeze_v2b", "post_hoc_addition": True, "spec_file": str(FREEZE_SPEC.relative_to(ROOT)),
               "spec_sha256": sha(FREEZE_SPEC.relative_to(ROOT)), "code_sha256": {p: sha(p) for p in CODE},
               "seeds": list(RT.TEST_SEEDS), "models": spec["models"], "text": spec["summary"]})
    print("freeze_v2b written")


def check(proto, models):
    fz = [e for e in RT.events() if e["event"] == "freeze_v2b"]
    if not fz:
        sys.exit("no freeze_v2b event. run --freeze first")
    fz = fz[-1]
    bad = [p for p, h in fz["code_sha256"].items() if sha(p) != h]
    if bad:
        sys.exit(f"code changed since freeze_v2b. {bad}")
    extra = [m for m in models if m not in fz["models"].get(proto, [])]
    if extra:
        sys.exit(f"not in the freeze_v2b model list of {proto}. {extra}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--mode", choices=["dev", "test"], default="dev")
    ap.add_argument("--protocol", choices=["P1", "P2", "P4", "P5", "P6"])
    ap.add_argument("--seeds", type=int, nargs="+")
    ap.add_argument("--models", nargs="+")
    ap.add_argument("--device", default="/GPU:0")
    a = ap.parse_args()
    if a.freeze:
        freeze()
        sys.exit(0)
    assert all(m in NV.NEW for m in a.models), a.models
    install()
    D.DEVICE[0] = a.device
    CTX["proto"] = a.protocol
    if a.mode == "test":
        assert set(a.seeds) <= set(RT.TEST_SEEDS), "test seeds are 20-24"
        check(a.protocol, a.models)
        D.MODE.update({"name": "test", "seeds": RT.TEST_SEEDS, "out": ROOT / "results" / "v2" / "test"})
        done = {(e["protocol"], e["seed"], e["model"]) for e in RT.events() if e["event"] == "test_v2b"}
    else:
        assert set(a.seeds) <= set(D.DEV), "dev seeds are 0-2"
        done = set()
    for seed in a.seeds:
        for m in a.models:
            if (a.protocol, seed, m) in done:
                print(f"skip {a.protocol} s{seed} {m}. already in the audit log", flush=True)
                continue
            o = D.run(a.protocol, seed, m)
            if a.mode == "test":
                RT.append({"event": "test_v2b", "protocol": a.protocol, "seed": seed, "model": m, "post_hoc": True,
                           "post_hoc_addition": True, "selected": o["selected"], "seconds": o["seconds"],
                           "test": {c: {k: v[k] for k in ("R@20", "tailR@20<20", "cold_R@20", "coldonly_R@10")
                                        if k in v} for c, v in o["test"].items()}})
            t = o["test"]
            line = " ".join(f"{c}:R20={v['R@20']:.3f}/rare={v['tailR@20<20']:.3f}"
                            + (f"/cold={v['cold_R@20']:.3f}/co={v['coldonly_R@10']:.3f}" if "cold_R@20" in v else "")
                            for c, v in t.items())
            vb = max(r["val"]["R@20"] for r in o["grid"])
            print(f"{a.protocol} s{seed} {m:12s} {o['n_cfg']:3d}cfg {o['seconds']:7.1f}s valbest={vb:.3f} {line}",
                  flush=True)
