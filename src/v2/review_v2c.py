"""v2c. Post hoc checks prompted by an automated external review (2026-12-01). Nothing here changes a frozen v2 or
v2b result. All test runs are logged as `test_v2c` events with post_hoc true, after a `freeze_v2c` event that records
the spec (results/v2/freeze_v2c.json) and the SHA-256 of the code below.

A. alpharec_fullneg. The AlphaRec-style model of src/v2/neural_v2.py with negatives drawn from the full catalogue
   (every technique the report lacks, cold ones included), as in the authors' sampler
   (ext/neural_refs/AlphaRec/models/General/base/abstract_data.py, randint_choice over all items minus the user's
   training items). The frozen alpharec draws negatives from the techniques seen in the fit matrix only. Everything
   else (grid, selection, P5 = P4 cold choice, scoring) is the frozen alpharec path of src/v2/run_neural_v2.py.
   fit_alpharec_full is a copy of neural_v2.fit_alpharec with that one change (marked CHANGED), so the hashed v2b
   file stays untouched.

usage. bin/py src/v2/review_v2c.py --freeze
       bin/py src/v2/review_v2c.py --mode test --protocol P4 --seeds 20 21 --device /GPU:0
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.models import linear as L  # noqa: E402
from src.models import neural as N  # noqa: E402
from src.v2 import dev as D  # noqa: E402
from src.v2 import neural_v2 as NV  # noqa: E402
from src.v2 import run_neural_v2 as RN  # noqa: E402
from src.v2 import run_test_v2 as RT  # noqa: E402

SPEC = ROOT / "results" / "v2" / "freeze_v2c.json"
CODE = ["src/v2/review_v2c.py", "src/v2/review_sens.py"]     # review_diag.py is descriptive (no test fit)
NAME = "alpharec_fullneg"
PROTOS = ("P4", "P6", "P5")


def fit_alpharec_full(X, T, tau, epochs=(25, 50, 100, 200), layers=2, dim=64, hidden=1536, n_neg=256, lr=5e-4,
                      batch=4096, seed=0, device="/GPU:0"):
    tf = NV._tf()
    m, n = X.shape
    d_in = T.shape[1]
    rng = np.random.default_rng(seed)
    du = X.sum(1)
    Tu = np.divide(X @ T, du[:, None], out=np.zeros((m, d_in)), where=du[:, None] > 0).astype(np.float32)
    Rn, _, di = N._norm_adj(X)
    uu, ii = np.nonzero(X)
    snaps = {}
    with tf.device(device):
        tf.random.set_seed(seed)
        g = tf.random.Generator.from_seed(seed)
        b1, b2 = 1.0 / math.sqrt(d_in), 1.0 / math.sqrt(hidden)
        W = {"w1": tf.Variable(g.uniform((d_in, hidden), -b1, b1)), "b1": tf.Variable(g.uniform((hidden,), -b1, b1)),
             "w2": tf.Variable(g.uniform((hidden, dim), -b2, b2)), "b2": tf.Variable(g.uniform((dim,), -b2, b2))}
        V = list(W.values())
        R = tf.constant(Rn)
        TuT, TiT = tf.constant(Tu), tf.constant(T.astype(np.float32))
        Xt = tf.constant(X.astype(np.float32))
        negmask = tf.ones([n], tf.float32)                                # CHANGED. full catalogue, cold included
        opt = tf.keras.optimizers.Adam(lr)

        def mlp(Z):
            return tf.nn.leaky_relu(Z @ W["w1"] + W["b1"], alpha=0.01) @ W["w2"] + W["b2"]

        def compute():
            u, i = mlp(TuT), mlp(TiT)
            us, its = [u], [i]
            for _ in range(layers):
                us.append(R @ its[-1])
                its.append(tf.transpose(R) @ us[-2])
            return tf.add_n(us) / (layers + 1), tf.add_n(its) / (layers + 1), its

        @tf.function
        def step(u, i):
            allow = negmask[None, :] * (1.0 - tf.gather(Xt, u))           # every technique the report lacks
            c = tf.cumsum(allow, axis=1)
            k = tf.floor(tf.random.uniform([tf.shape(u)[0], n_neg]) * c[:, -1:]) + 1.0
            j = tf.searchsorted(c, k, side="left", out_type=tf.int32)
            with tf.GradientTape() as tape:
                U, I, _ = compute()
                pu = tf.math.l2_normalize(tf.gather(U, u), axis=1)
                In = tf.math.l2_normalize(I, axis=1)
                Sall = pu @ tf.transpose(In) / tau
                pos = tf.gather(Sall, i[:, None], batch_dims=1)[:, 0]
                neg = tf.gather(Sall, j, batch_dims=1)
                loss = tf.reduce_mean(tf.reduce_logsumexp(tf.concat([pos[:, None], neg], 1), axis=1) - pos)
            opt.apply_gradients(zip(tape.gradient(loss, V), V))
            return loss

        nnz = len(uu)
        spe = int(np.ceil(nnz / batch))
        for ep in range(1, max(epochs) + 1):
            perm = rng.permutation(nnz)
            for b in range(spe):
                sel = perm[b * batch:(b + 1) * batch]
                step(tf.constant(uu[sel], tf.int32), tf.constant(ii[sel], tf.int32))
            if ep in epochs:
                _, I, its = compute()
                snaps[ep] = {"W": {k: v.numpy() for k, v in W.items()}, "I": I.numpy(),
                             "its": [e.numpy() for e in its]}
    return {"snaps": snaps, "di": di, "layers": layers, "T": T.astype(np.float32)}


def _fit(X, hp):
    key = NV._xkey(X, D.SEED[0], m=NAME, tau=hp["tau"])
    if key not in NV._CACHE:
        eps = tuple(sorted({g["epochs"] for g in RN.ALPHA_GRID}))
        NV._remember(key, fit_alpharec_full(X, D.bge().astype(np.float32), tau=hp["tau"], epochs=eps,
                                            seed=D.SEED[0], device=D.DEVICE[0]))
    st = NV._CACHE[key]
    return {**{k: v for k, v in st.items() if k != "snaps"}, "snap": st["snaps"][hp["epochs"]]}


def install():
    spec0, score0 = D.spec, D._score

    def spec(name):
        return (RN.ALPHA_GRID, _fit) if name == NAME else spec0(name)

    def _score(name, B, obs, freq, hp):
        if name == NAME:        # frozen alpharec scoring. row z-score, rounded
            return np.round(L.zscore_rows(np.asarray(NV.score_alpharec(B, obs), dtype=np.float64)), D.TIE_DECIMALS)
        return score0(name, B, obs, freq, hp)
    D.spec, D._score = spec, _score


def sha(p):
    return hashlib.sha256((ROOT / p).read_bytes()).hexdigest()


def freeze():
    if any(e["event"] == "freeze_v2c" for e in RT.events()):
        sys.exit("freeze_v2c already recorded")
    spec = json.loads(SPEC.read_text())
    RT.append({"event": "freeze_v2c", "post_hoc": True, "spec_file": str(SPEC.relative_to(ROOT)),
               "spec_sha256": sha(SPEC.relative_to(ROOT)), "code_sha256": {p: sha(p) for p in CODE},
               "seeds": list(RT.TEST_SEEDS), "text": spec["summary"]})
    print("freeze_v2c written")


def check():
    fz = [e for e in RT.events() if e["event"] == "freeze_v2c"]
    if not fz:
        sys.exit("no freeze_v2c event. run --freeze first")
    bad = [p for p, h in fz[-1]["code_sha256"].items() if sha(p) != h]
    if bad:
        sys.exit(f"code changed since freeze_v2c. {bad}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--mode", choices=["dev", "test"], default="dev")
    ap.add_argument("--protocol", choices=PROTOS)
    ap.add_argument("--seeds", type=int, nargs="+")
    ap.add_argument("--device", default="/GPU:0")
    a = ap.parse_args()
    if a.freeze:
        freeze()
        sys.exit(0)
    install()
    D.DEVICE[0] = a.device
    RN.CTX["proto"] = a.protocol
    if a.mode == "test":
        assert set(a.seeds) <= set(RT.TEST_SEEDS)
        check()
        D.MODE.update({"name": "test", "seeds": RT.TEST_SEEDS, "out": ROOT / "results" / "v2" / "test"})
        done = {(e["protocol"], e["seed"]) for e in RT.events() if e["event"] == "test_v2c" and e["model"] == NAME}
    else:
        assert set(a.seeds) <= set(D.DEV)
        done = set()
    for seed in a.seeds:
        if (a.protocol, seed) in done:
            print(f"skip {a.protocol} s{seed}. already in the audit log", flush=True)
            continue
        o = D.run(a.protocol, seed, NAME)
        if a.mode == "test":
            RT.append({"event": "test_v2c", "protocol": a.protocol, "seed": seed, "model": NAME, "post_hoc": True,
                       "selected": o["selected"], "seconds": o["seconds"],
                       "test": {c: {k: v[k] for k in ("R@20", "tailR@20<20", "cold_R@20", "coldonly_R@10") if k in v}
                                for c, v in o["test"].items()}})
        line = " ".join(f"{c}:R20={v['R@20']:.3f}/cold={v.get('cold_R@20', float('nan')):.3f}"
                        f"/co={v.get('coldonly_R@10', float('nan')):.3f}" for c, v in o["test"].items())
        print(f"{a.protocol} s{seed} {NAME} {o['n_cfg']}cfg {o['seconds']:.0f}s {line}", flush=True)
