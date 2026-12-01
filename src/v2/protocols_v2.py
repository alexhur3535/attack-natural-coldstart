"""v2 protocols. P1, P2, P4 come from src/eval/protocols.py. P5 is new.

P5 (natural cold start). Techniques whose ATT&CK STIX `created` date is on or after CUTOFF are removed from
the training matrix (like P4), so the model must rank techniques that ATT&CK added after its training data was
labelled. Same report split and folds as P1, final fit on train only (val reports would bring them back).
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from src.eval import protocols as P

ROOT = Path(__file__).resolve().parents[2]
CUTOFF = "2022-01-01"


@lru_cache(maxsize=1)
def created_dates():
    objs = json.loads((ROOT / "data/raw/tie/enterprise-attack.json").read_text())["objects"]
    out = {}
    for o in objs:
        if o.get("type") == "attack-pattern":
            for r in o.get("external_references", []):
                if r.get("source_name") == "mitre-attack":
                    out[r["external_id"]] = o["created"][:10]
    return out


def new_mask(techs, cutoff=CUTOFF):
    cr = created_dates()
    return np.array([cr.get(t, "0000") >= cutoff for t in techs])


def p5(X, techs, seed, ratios=P.RATIOS, cutoff=CUTOFF, strict_val=True):
    """strict_val (v2 design change before the freeze, 2026-11-28). At selection time no labelled report can
    contain a technique that ATT&CK had not yet published, so the new techniques are removed from the validation
    reports too (neither observed nor hidden). The validation fold then has no cold targets, and a cold criterion
    on P5 must come from elsewhere (dev.py takes it from the P4 selection of the same seed and model)."""
    tr, va, te = P._three_way(P._report_perm(len(X), seed), ratios)
    cold = new_mask(techs, cutoff)
    Xtr = X[tr].copy()
    Xtr[:, cold] = 0
    Xva = X[va].copy()
    if strict_val:
        Xva[:, cold] = 0
    val = P.half_fold(Xva, va, seed + 100)
    test = P.half_fold(X[te], te, seed)
    val.target_mask = cold
    test.target_mask = cold
    return P.Split("P5", seed, Xtr, Xtr, val, test, dict(cold=cold, cutoff=cutoff, train_rows=tr,
                                                         val_rows=va, test_rows=te))


EDGES = (0, 1, 2, 5, 10, 20, 50, 100, 200, 10 ** 9)


def matched_cold(freq, new, seed, edges=EDGES):
    """Random techniques created before the cutoff whose train+val frequency histogram matches that of the new
    techniques (bins EDGES). New techniques with zero frequency are matched in the next bin (a zero-frequency
    item has no targets). A bin short of candidates passes its deficit to the next bin up, and the last bin down."""
    rng = np.random.default_rng(seed + 600)
    idx = np.searchsorted(np.asarray(edges), freq, side="right") - 1
    nb = len(edges) - 1
    need = np.bincount(idx[new], minlength=nb)
    need[1] += need[0]
    need[0] = 0
    pool = (~new) & (freq > 0)
    chosen = np.zeros(len(freq), dtype=bool)
    order = list(range(1, nb)) + list(range(nb - 2, 0, -1))
    carry = 0
    for b in order:
        k = need[b] + carry
        need[b] = 0
        avail = np.flatnonzero(pool & (idx == b) & ~chosen)
        t = min(k, len(avail))
        if t:
            chosen[rng.choice(avail, size=t, replace=False)] = True
        carry = k - t
    assert chosen.sum() == new.sum(), (chosen.sum(), new.sum())
    return chosen


def p6(X, techs, seed, ratios=P.RATIOS, cutoff=CUTOFF):
    """P6 (v2, 2026-11-28, before the freeze). Frequency-matched random cold start. Same as P4 but the removed
    techniques are a random set of pre-cutoff techniques whose frequency histogram matches the P5 new techniques.
    It separates rarity from novelty. P4 vs P6 shows the effect of rarity, P6 vs P5 the effect of being new
    (knowledge neighbours that are new too, a shifted usage). Validation keeps the cold targets (simulated cold, so
    a cold criterion can be tuned here and transferred to P5)."""
    tr, va, te = P._three_way(P._report_perm(len(X), seed), ratios)
    new = new_mask(techs, cutoff)
    cold = matched_cold(X[np.concatenate([tr, va])].sum(0), new, seed)
    Xtr = X[tr].copy()
    Xtr[:, cold] = 0
    val = P.half_fold(X[va], va, seed + 100)
    test = P.half_fold(X[te], te, seed)
    val.target_mask = cold
    test.target_mask = cold
    return P.Split("P6", seed, Xtr, Xtr, val, test, dict(cold=cold, cutoff=cutoff, train_rows=tr, val_rows=va,
                                                         test_rows=te))
