"""Shared helpers for tune.py and run_test.py."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import dataset  # noqa: E402
from src.eval import protocols as P  # noqa: E402
from src.knowledge import stix, matrices as KM  # noqa: E402

DEV_SEEDS = (0, 1, 2)
TEST_SEEDS = (5, 6, 7, 8, 9)
# P4 re-measure after the post hoc cold-score calibration (user decision 11/19, option 2). Seeds 5 to 9
# of P4 were already seen by the diagnostic, so P4 is measured again on these fresh seeds. They are used
# only for P1 validation tuning (P4 reuses the P1 selection), P4 validation and P4 tests.
P4_SEEDS = (10, 11, 12, 13, 14)
SELECTED = ROOT / "configs" / "selected"
LOCKED = ROOT / "data" / "locked"
RUNS = ROOT / "results" / "runs"
AUDIT = ROOT / "results" / "audit_log.jsonl"
TAIL_LOSS = 0.01


@lru_cache(maxsize=1)
def data():
    return dataset.load()


@lru_cache(maxsize=1)
def attack():
    return stix.load()


@lru_cache(maxsize=1)
def early():
    ds, att = data(), attack()
    return P.early_mask(ds.techs, {t: att.tactics(t) for t in ds.techs}, att.tactic_order)


_CONTENT = ("txt", "hier", "tac", "dc", "mit")
# Knowledge priors (name -> source weights before normalisation). 'use' is the
# source-aware usage graph (split dependent), 'useleak' keeps every relation.
PRIOR_SPECS = {
    "th": {"txt": 1, "hier": 1},                      # diagnostic setting (handoff 2.3)
    **{m: {m: 1} for m in _CONTENT},
    "use": {"use_sa": 1}, "useleak": {"use_leak": 1},
    "all": {m: 1 for m in _CONTENT},
    **{f"all-{d}": {m: 1 for m in _CONTENT if m != d} for d in _CONTENT},
    "all+use": {**{m: 1 for m in _CONTENT}, "use_sa": 1},
    "all+useleak": {**{m: 1 for m in _CONTENT}, "use_leak": 1},
    "th+use": {"txt": 1, "hier": 1, "use_sa": 1},
    "th+useleak": {"txt": 1, "hier": 1, "use_leak": 1},
    "emb": {"emb": 1},                                # E9. bge-m3 instead of TF-IDF
    "eh": {"emb": 1, "hier": 1},
}
EMB_PATH = ROOT / "data" / "processed" / "tech_emb_bge_m3.npz"


@lru_cache(maxsize=1)
def base_mats():
    """Split-independent similarity matrices and the usage relations."""
    ds, att = data(), attack()
    rels = KM.use_relations(ds.techs, att)
    mats = {"txt": KM.k_txt(ds.techs, att), "hier": KM.k_hier(ds.techs), "tac": KM.k_tac(ds.techs, att),
            "dc": KM.k_dc(ds.techs, att)[0], "mit": KM.k_mit(ds.techs, att)[0],
            "use_leak": KM.k_use(ds.techs, att, rels=rels)[0]}
    return mats, rels


def eval_urls(split) -> frozenset:
    """URLs of the evaluation reports (validation and test) of a report-level split."""
    ds = data()
    rows = np.concatenate([split.meta["val_rows"], split.meta["test_rows"]])
    return frozenset().union(*[ds.urls[r] for r in rows])


SHUF_BINS = (5, 20, 100, 500)


def shuffled_prior(P, freq, seed, r):
    """E15 (11/21, post hoc, pre-registered). Relabel techniques by a permutation within training-frequency
    bins (<5, 5-19, 20-99, 100-499, >=500). P_shuf = P[pi][:, pi], so each row keeps its nonzero count and
    weight profile and each node keeps its frequency bin, while the identity of the neighbours is scrambled."""
    rng = np.random.default_rng([seed, r, 15])
    b = np.digitize(freq, SHUF_BINS)
    pi = np.arange(len(freq))
    for v in np.unique(b):
        idx = np.flatnonzero(b == v)
        pi[idx] = rng.permutation(idx)
    return P[np.ix_(pi, pi)]


def priors(split=None, names=("th",)):
    """dict name -> P for KR-EASE. Source-aware 'use' needs the split (P1 to P4).
    'thshuf<r>' is the E15 frequency-matched shuffle of 'th' (draw r, needs the split)."""
    names = list(names)
    shuf = [n for n in names if n.startswith("thshuf")]
    if shuf:
        if split is None:
            raise ValueError("shuffled prior needs a split")
        base = priors(split, ["th"])["th"]
        out = priors(split, [n for n in names if n not in shuf]) if len(shuf) < len(names) else {}
        for n in shuf:
            out[n] = shuffled_prior(base, split.Xtr.sum(0), split.seed, int(n[len("thshuf"):]))
        return {n: out[n] for n in names}
    mats, rels = base_mats()
    if any("emb" in PRIOR_SPECS[n] for n in names):
        mats = {**mats, "emb": KM.k_emb(data().techs, EMB_PATH)}
    if any("use_sa" in PRIOR_SPECS[n] for n in names):
        if split is None or "val_rows" not in split.meta:
            raise ValueError("source-aware usage prior needs a report-level split")
        ds, att = data(), attack()
        K, dropped = KM.k_use(ds.techs, att, exclude_urls=eval_urls(split), rels=rels)
        mats = {**mats, "use_sa": K}
        print(f"  use_sa {split.name} seed{split.seed} dropped {dropped} of {len(rels)} relations", flush=True)
    return {n: KM.prior(mats, PRIOR_SPECS[n]) for n in names}


def prior_names(models):
    """krease_<prior> and krease_<prior>@<cold form> both need prior <prior>."""
    return list(dict.fromkeys(m.split("_", 1)[1].split("@")[0] for m in models
                              if m.startswith(("krease_", "content_", "fusion_", "fusion100_"))))


def split(proto, seed):
    ds = data()
    if proto == "P0":
        return P.p0(ds.X, seed)
    if proto == "P1":
        return P.p1(ds.X, seed)
    if proto == "P2":
        return P.p2(ds.X, ds.comp, seed)
    if proto == "P3":
        return P.p3(ds.X, early(), seed)
    if proto == "P4":
        return P.p4(ds.X, seed)
    if proto == "P3R":
        return P.p3r(ds.X, early(), seed)
    raise ValueError(proto)


def eval_modes(proto):
    """(exclude_obs, ties) pairs. The first one is the selection metric."""
    if proto == "P0":
        return [(False, "pessimistic"), (True, "stable")]   # TIE-faithful first
    return [(True, "stable")]


def mode_tag(excl, ties):
    return "excl" if excl else "tie"


def select(rows, tail_loss=TAIL_LOSS):
    """rows. list of {hp, val} where val has R@20 and tailR@20<20.
    overall = argmax R@20. tail = argmax tail recall s.t. R@20 >= best R@20 - tail_loss."""
    best = max(rows, key=lambda r: r["val"]["R@20"])
    ok = [r for r in rows if r["val"]["R@20"] >= best["val"]["R@20"] - tail_loss
          and np.isfinite(r["val"]["tailR@20<20"])]
    tail = max(ok, key=lambda r: (r["val"]["tailR@20<20"], r["val"]["R@20"])) if ok else best
    return {"overall": best["hp"], "tail": tail["hp"]}


def sha256_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def git_rev():
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                                       text=True).strip()
    except Exception:
        return "nogit"


def git_dirty():
    try:
        out = subprocess.check_output(["git", "-C", str(ROOT), "status", "--porcelain", "src", "configs"],
                                      text=True)
        return bool(out.strip())
    except Exception:
        return True


def jdump(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=float))
