"""v2 knowledge discovery analyses on the full TIE matrix (relation mining, no test folds involved).

KD1  Knowledge -> data. How strongly does each ATT&CK relation align with the data association between
     techniques? Data association A = symmetrised EASE weights (conditional, partial-correlation-like) on all
     reports, plus raw co-occurrence lift for comparison. Per relation. link density, mean A on linked pairs
     relative to all pairs, ROC AUC of A for the link, and the share of the strongest data associations
     (top 1 percent of A) that the relation explains.
KD2  Data -> knowledge. Held-out relation recovery. Hide one relation h. Among pairs not linked by any of the
     remaining given relations, rank by a data association score and measure precision@k of h-links against
     the base rate (enrichment). External relations from MITRE D3FEND 1.6.0 (shared offensive digital artifact,
     shared defensive countermeasure) are never part of the given relations.
     Scores compared. EASE association, co-occurrence lift, raw co-occurrence count.

usage. bin/py src/v2/kd.py  -> results/v2/kd/{kd1.csv, kd2.csv, kd2_top_unexplained.csv}
"""
from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.eval import common as C  # noqa: E402
from src.knowledge import matrices as KM  # noqa: E402
from src.models import linear as L  # noqa: E402

OUT = C.ROOT / "results" / "v2" / "kd"
D3F_CSV = Path("data/raw/d3fend/d3fend-attack-mappings_v1.6.0_attack19.1.csv")
GIVEN = ("hier", "tac", "dc", "mit", "txt10", "emb10")
EXTERNAL = ("d3f_art", "d3f_def")


def topk_link(K, k=10):
    Lk = np.zeros_like(K, dtype=bool)
    idx = np.argsort(-K, axis=1)[:, :k]
    rows = np.arange(len(K))[:, None]
    Lk[rows, idx] = K[rows, idx] > 0
    return Lk | Lk.T


def d3f_sets(techs):
    art, dfn = defaultdict(set), defaultdict(set)
    with open(D3F_CSV) as fh:
        for r in csv.DictReader(fh):
            t = r["attack_id"]
            if r["off_artifact_label"]:
                art[t].add(r["off_artifact_label"])
            if r["def_tech_id"]:
                dfn[t].add(r["def_tech_id"])
    return [art.get(t, set()) for t in techs], [dfn.get(t, set()) for t in techs]


def share(sets):
    n = len(sets)
    Lm = np.zeros((n, n), dtype=bool)
    inv = defaultdict(list)
    for i, s in enumerate(sets):
        for x in s:
            inv[x].append(i)
    for members in inv.values():
        mm = np.array(members)
        Lm[np.ix_(mm, mm)] = True
    has = np.array([len(s) > 0 for s in sets])
    return Lm, has


def links():
    ds, att = C.data(), C.attack()
    techs = ds.techs
    mats, _ = C.base_mats()
    out = {"hier": KM.k_hier(techs) > 0, "tac": KM.k_tac(techs, att) > 0, "dc": mats["dc"] > 0,
           "mit": mats["mit"] > 0, "txt10": topk_link(mats["txt"]), "emb10": topk_link(KM.k_emb(techs, C.EMB_PATH))}
    a_sets, d_sets = d3f_sets(techs)
    out["d3f_art"], has_a = share(a_sets)
    out["d3f_def"], has_d = share(d_sets)
    # coverage masks. a relation can only be judged on pairs whose both ends have data for it
    cov = {r: np.ones(len(techs), bool) for r in out}
    cov["dc"] = mats["dc"].sum(1) > 0
    cov["mit"] = mats["mit"].sum(1) > 0
    cov["d3f_art"], cov["d3f_def"] = has_a, has_d
    for r in out:
        np.fill_diagonal(out[r], False)
    return out, cov


def associations(X, lam=200.0):
    B = L.fit_ease(X, lam)
    A = (B + B.T) / 2
    G = X.T @ X
    f = X.sum(0)
    lift = G * len(X) / np.maximum(np.outer(f, f), 1.0)
    return {"ease": A, "lift": lift, "count": G.astype(float)}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ds = C.data()
    X = ds.X.astype(np.float64)
    n = X.shape[1]
    Ls, cov = links()
    As = associations(X)
    iu = np.triu_indices(n, 1)
    # KD1
    rows = []
    A = As["ease"]
    a = A[iu]
    top = a >= np.quantile(a, 0.99)
    for r, Lm in Ls.items():
        cm = np.outer(cov[r], cov[r])[iu]
        lm = Lm[iu]
        aa, ll = a[cm], lm[cm]
        rows.append(dict(relation=r, kind="external" if r in EXTERNAL else "given", n_pairs=int(cm.sum()),
                         density=round(ll.mean(), 4),
                         mean_A_ratio=round(aa[ll].mean() / aa.mean(), 2) if ll.any() else "",
                         auc_ease=round(roc_auc_score(ll, aa), 3) if 0 < ll.mean() < 1 else "",
                         auc_lift=round(roc_auc_score(ll, As["lift"][iu][cm]), 3) if 0 < ll.mean() < 1 else "",
                         auc_count=round(roc_auc_score(ll, As["count"][iu][cm]), 3) if 0 < ll.mean() < 1 else "",
                         top1pct_explained=round(lm[top & cm].mean(), 3) if (top & cm).any() else ""))
    anyg = np.zeros(len(iu[0]), bool)
    for r in GIVEN:
        anyg |= Ls[r][iu]
    anyg_notac = np.zeros(len(iu[0]), bool)
    for r in GIVEN:
        if r != "tac":
            anyg_notac |= Ls[r][iu]
    rows.append(dict(relation="any_given", kind="given", n_pairs=len(a), density=round(anyg.mean(), 4),
                     top1pct_explained=round(anyg[top].mean(), 3)))
    rows.append(dict(relation="any_given_except_tac", kind="given", n_pairs=len(a),
                     density=round(anyg_notac.mean(), 4), top1pct_explained=round(anyg_notac[top].mean(), 3)))
    _write(OUT / "kd1.csv", rows)
    # KD2 held-out relation recovery
    rows = []
    for h in ("hier", "dc", "mit", "txt10", "emb10") + EXTERNAL:
        others = [r for r in GIVEN if r != h and r != "tac"]
        expl = np.zeros(len(iu[0]), bool)
        for r in others:
            expl |= Ls[r][iu]
        cm = np.outer(cov[h], cov[h])[iu]
        cand = (~expl) & cm
        target = Ls[h][iu][cand]
        base = target.mean()
        for sname, S in As.items():
            s = S[iu][cand]
            order = np.argsort(-s, kind="stable")
            for k in (100, 500, 2000):
                p = target[order[:k]].mean()
                rows.append(dict(heldout=h, score=sname, k=k, n_candidates=int(cand.sum()),
                                 base_rate=round(base, 4), precision=round(p, 3),
                                 enrichment=round(p / base, 2) if base > 0 else ""))
    _write(OUT / "kd2.csv", rows)
    # top data associations that no given relation (including tactic) explains, with D3FEND evidence
    att = C.attack()
    cand = ~anyg
    s = a.copy()
    s[~cand] = -np.inf
    order = np.argsort(-s)[:40]
    tops = []
    for o in order:
        i, j = iu[0][o], iu[1][o]
        ti, tj = ds.techs[i], ds.techs[j]
        tops.append(dict(i=ti, j=tj, name_i=att.tech[ti]["name"] if ti in att.tech else "",
                         name_j=att.tech[tj]["name"] if tj in att.tech else "", ease=round(a[o], 4),
                         cooc=int(As["count"][i, j]), lift=round(As["lift"][i, j], 2),
                         d3f_art=bool(Ls["d3f_art"][i, j]), d3f_def=bool(Ls["d3f_def"][i, j])))
    _write(OUT / "kd2_top_unexplained.csv", tops)
    print((OUT / "kd1.csv").read_text())
    print((OUT / "kd2.csv").read_text())


def _write(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, keys)
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()


def kd3(k=200):
    """KD3. What kind of relation do the strongest unexplained data associations carry? Among pairs not linked
    by hier, dc, mit, txt10, emb10 (tactic sharing allowed), compare the top-k by EASE association with all such
    pairs on (a) tactic relation. same tactic, adjacent in the matrix order, two or more apart, and (b) platform.
    both techniques limited to the same non-Windows platform family (macOS, Linux, cloud/SaaS/IaaS, network,
    containers, mobile excluded)."""
    ds, att = C.data(), C.attack()
    techs = ds.techs
    X = ds.X.astype(np.float64)
    Ls, _ = links()
    A = associations(X)["ease"]
    n = len(techs)
    iu = np.triu_indices(n, 1)
    expl = np.zeros(len(iu[0]), bool)
    for r in ("hier", "dc", "mit", "txt10", "emb10"):
        expl |= Ls[r][iu]
    pos = {t: i for i, t in enumerate(att.tactic_order)}
    tacs = [[pos[x] for x in att.tactics(t) if x in pos] for t in techs]
    fam = {"macOS": "mac", "Linux": "linux", "IaaS": "cloud", "SaaS": "cloud", "Office Suite": "cloud",
           "Identity Provider": "cloud", "Google Workspace": "cloud", "Azure AD": "cloud", "Office 365": "cloud",
           "Network": "net", "Network Devices": "net", "Containers": "cont", "ESXi": "esxi", "Windows": "win",
           "PRE": "pre"}
    plats = []
    for t in techs:
        o = att.tech.get(t, {})
        plats.append({fam.get(p, p) for p in o.get("x_mitre_platforms", [])})

    def rel(i, j):
        a, b = tacs[i], tacs[j]
        if not a or not b:
            return "none"
        d = min(abs(x - y) for x in a for y in b)
        return "same" if d == 0 else "adjacent" if d == 1 else "far"

    def nonwin_same(i, j):
        pi, pj = plats[i] - {"win"}, plats[j] - {"win"}
        return bool(pi) and pi == pj and "win" not in plats[i] | plats[j]

    cand = np.flatnonzero(~expl)
    s = A[iu][cand]
    top = cand[np.argsort(-s)[:k]]
    rng = np.random.default_rng(0)
    base = rng.choice(cand, size=min(20000, len(cand)), replace=False)
    rows = []
    for name, sel in (("top", top), ("all_unexplained", base)):
        rs = [rel(iu[0][o], iu[1][o]) for o in sel]
        nw = [nonwin_same(iu[0][o], iu[1][o]) for o in sel]
        rows.append(dict(set=name, n=len(sel), same=round(np.mean([r == "same" for r in rs]), 3),
                         adjacent=round(np.mean([r == "adjacent" for r in rs]), 3),
                         far=round(np.mean([r == "far" for r in rs]), 3),
                         nonwindows_same_platform=round(np.mean(nw), 3)))
    _write(OUT / "kd3.csv", rows)
    print((OUT / "kd3.csv").read_text())


def kd4(protocols=("P4", "P6", "P5"), seeds=(0, 1, 2)):
    """KD4. Why a random cold protocol (P4) and the natural one (P5) disagree. Descriptive statistics of the
    cold sets, no model involved.
      prior_mass_from_cold  share of a cold technique's knowledge in-weight (column of P) that comes from other
                            cold techniques (uniform mix of the six relations, and text + hierarchy). A 2-hop
                            transfer through warm columns cannot use that share.
      cooc_with_cold        share of a cold technique's co-occurrence (full matrix, off-diagonal) that is with
                            other cold techniques.
      obs_cold_share        among test reports with a hidden cold target, the share whose observed half has a
                            cold technique (only the direct prior can use it, a cold row of B is zero).
      target_share          cold targets over all hidden targets in the test fold, and items share n_cold / n.
    """
    from src.v2 import dev as D
    ds = C.data()
    X = ds.X.astype(np.float64)
    G = X.T @ X
    np.fill_diagonal(G, 0)
    Pu = D.mix({r: 1 for r in D.RELS})
    Pt = D.mix({"txt": 1, "hier": 1})
    rows = []
    for proto in protocols:
        for seed in seeds:
            s = D.split(proto, seed)
            cold = s.meta["cold"]
            cj = np.flatnonzero(cold)

            def from_cold(P):
                col = P[:, cj]
                tot = col.sum(0)
                return float(np.mean(np.where(tot > 0, col[cold].sum(0) / np.maximum(tot, 1e-12), np.nan)))
            gc = G[:, cj]
            gt = gc.sum(0)
            co = float(np.nanmean(np.where(gt > 0, gc[cold].sum(0) / np.maximum(gt, 1e-12), np.nan)))
            hc = s.test.hid[:, cold].sum(1) > 0
            oc = (s.test.obs[:, cold].sum(1) > 0)[hc].mean()
            rows.append(dict(protocol=proto, seed=seed, n_cold=int(cold.sum()),
                             prior_mass_from_cold_uni=round(from_cold(Pu), 3),
                             prior_mass_from_cold_th=round(from_cold(Pt), 3), cooc_with_cold=round(co, 3),
                             obs_cold_share=round(float(oc), 3),
                             target_share=round(float(s.test.hid[:, cold].sum() / s.test.hid.sum()), 4),
                             item_share=round(float(cold.mean()), 3),
                             mean_full_freq=round(float(X[:, cold].sum(0).mean()), 1)))
    tag = "_".join(str(x) for x in seeds)
    _write(OUT / f"kd4_seeds{tag}.csv", rows)
    print((OUT / f"kd4_seeds{tag}.csv").read_text())
