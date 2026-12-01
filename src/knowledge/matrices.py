"""Knowledge similarity matrices K_m (handoff 5.1). Diagonal 0. Row top-k
sparsification and normalisation happen in `prior`.
K_txt  TF-IDF cosine of name + description (citations removed)
K_hier same parent technique (includes parent-child)
K_tac  Jaccard of tactics
K_dc   Jaccard of data components. ATT&CK >= 18 path. detection-strategy -detects->
       technique, strategy.x_mitre_analytic_refs -> analytic, analytic
       .x_mitre_log_source_references[].x_mitre_data_component_ref
K_mit  Jaccard of mitigations (course-of-action -mitigates-> technique)
K_emb  cosine of bge-m3 dense embeddings of name + description (E9, negatives clipped
       to 0), embeddings from src/knowledge/embed_bge.py
K_use  cosine of technique columns of the actor x technique 'uses' matrix (intrusion-set,
       malware, tool, campaign). Source-aware variant drops a relationship when all of
       its reference URLs are in `exclude_urls` (the evaluation reports' URLs)."""
from __future__ import annotations

import numpy as np

from src.data.dataset import norm_url
from sklearn.feature_extraction.text import TfidfVectorizer


def k_txt(techs, att):
    V = TfidfVectorizer(stop_words="english", sublinear_tf=True, min_df=2).fit_transform(
        [att.text(t) for t in techs])
    K = (V @ V.T).toarray()
    np.fill_diagonal(K, 0.0)
    return K


def k_hier(techs):
    par = np.array([t.split(".")[0] for t in techs])
    K = (par[:, None] == par[None, :]).astype(np.float64)
    np.fill_diagonal(K, 0.0)
    return K


def _jaccard(sets):
    n = len(sets)
    K = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            u = sets[i] | sets[j]
            if u:
                K[i, j] = K[j, i] = len(sets[i] & sets[j]) / len(u)
    return K


def k_tac(techs, att):
    return _jaccard([set(att.tactics(t)) for t in techs])


def topk_rownorm(K, k=50):
    """Keep the k largest entries per row (ties at the cut resolved by argsort order),
    then normalise rows to sum 1. Same as krease_check.py."""
    K = K.copy()
    for i in range(len(K)):
        if (K[i] > 0).sum() > k:
            K[i, np.argsort(K[i])[:-k]] = 0
    s = K.sum(1, keepdims=True)
    return np.divide(K, s, out=np.zeros_like(K), where=s > 0)


def prior(mats: dict, weights: dict, k=50):
    w = {m: v for m, v in weights.items() if v > 0}
    tot = sum(w.values())
    n = next(iter(mats.values())).shape[0]
    P = np.zeros((n, n))
    for m, v in w.items():
        P += (v / tot) * topk_rownorm(mats[m], k)
    return P


def tech_index(techs, att):
    sid = {att.tech[t]["id"]: j for j, t in enumerate(techs) if t in att.tech}
    return sid


def k_dc(techs, att):
    sid = tech_index(techs, att)
    sets = [set() for _ in techs]
    for r in att.relationships("detects"):
        j = sid.get(r["target_ref"])
        det = att.by_id.get(r["source_ref"])
        if j is None or det is None:
            continue
        for an_id in det.get("x_mitre_analytic_refs", []):
            an = att.by_id.get(an_id)
            if an is None or an.get("x_mitre_deprecated") or an.get("revoked"):
                continue
            for ls in an.get("x_mitre_log_source_references", []):
                if ls.get("x_mitre_data_component_ref"):
                    sets[j].add(ls["x_mitre_data_component_ref"])
    return _jaccard(sets), sets


def k_mit(techs, att):
    sid = tech_index(techs, att)
    sets = [set() for _ in techs]
    for r in att.relationships("mitigates"):
        j = sid.get(r["target_ref"])
        if j is not None:
            sets[j].add(r["source_ref"])
    return _jaccard(sets), sets


USE_ACTORS = ("intrusion-set", "malware", "tool", "campaign")


def use_relations(techs, att):
    """List of (actor_stix_id, technique_col, set_of_normalised_ref_urls)."""
    sid = tech_index(techs, att)
    out = []
    for r in att.relationships("uses"):
        j = sid.get(r["target_ref"])
        src = att.by_id.get(r["source_ref"])
        if j is None or src is None or src.get("type") not in USE_ACTORS:
            continue
        urls = {norm_url(x.get("url", "")) for x in r.get("external_references", []) if x.get("url")}
        out.append((r["source_ref"], j, urls - {""}))
    return out


def k_use(techs, att, exclude_urls=frozenset(), rels=None):
    rels = rels if rels is not None else use_relations(techs, att)
    actors = sorted({a for a, _, _ in rels})
    aidx = {a: i for i, a in enumerate(actors)}
    A = np.zeros((len(actors), len(techs)))
    dropped = 0
    for a, j, urls in rels:
        if exclude_urls and urls and urls <= exclude_urls:
            dropped += 1
            continue
        A[aidx[a], j] = 1.0
    C = A.T @ A
    d = np.sqrt(np.diag(C))
    d[d == 0] = 1.0
    K = C / d[:, None] / d[None, :]
    np.fill_diagonal(K, 0.0)
    return K, dropped


def k_emb(techs, path):
    z = np.load(path)
    assert list(z["tids"]) == list(techs), "embedding order differs from matrix columns"
    E = z["E"].astype(np.float64)
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    K = np.clip(E @ E.T, 0.0, None)
    np.fill_diagonal(K, 0.0)
    return K
