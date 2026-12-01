# src/probe/tie_tail.py  (EASE에 설명 TF-IDF, 계층, 인기도 보정을 선형 결합, 검증셋 격자 탐색)
import json, re, sys, random, numpy as np, collections
from sklearn.feature_extraction.text import TfidfVectorizer
R = json.load(open(sys.argv[1]))['reports']; objs = json.load(open(sys.argv[2]))['objects']
techs = sorted({t for r in R for t in r['mitre_techniques']}); T = {t: i for i, t in enumerate(techs)}; n = len(techs)
X = np.zeros((len(R), n), dtype=np.float32)
for u, r in enumerate(R):
    for t in r['mitre_techniques']: X[u, T[t]] = 1
desc = {}
for o in objs:
    if o.get('type') == 'attack-pattern' and not o.get('revoked'):
        tid = next((r['external_id'] for r in o.get('external_references', []) if r.get('source_name') == 'mitre-attack'), None)
        if tid in T: desc[tid] = o.get('name', '') + '. ' + re.sub(r'\(Citation:[^)]*\)', ' ', o.get('description', ''))
V = TfidfVectorizer(stop_words='english', sublinear_tf=True, min_df=2).fit_transform([desc.get(t, t) for t in techs])
Stxt = (V @ V.T).toarray(); np.fill_diagonal(Stxt, 0)
par = {t: t.split('.')[0] for t in techs}
H = np.array([[1.0 if i != j and par[a] == par[b] else 0.0 for j, b in enumerate(techs)] for i, a in enumerate(techs)], dtype=np.float32)
def ease_B(Xtr, lam=200.0):
    P = np.linalg.inv(Xtr.T @ Xtr + lam * np.eye(n)); B = -P / np.diag(P)[None, :]; np.fill_diagonal(B, 0); return B
def fold(Xte, seed):
    rng = np.random.default_rng(seed); obs = np.zeros_like(Xte); hid = np.zeros_like(Xte); keep = []
    for i, row in enumerate(Xte):
        pos = np.flatnonzero(row)
        if len(pos) < 2: continue
        rng.shuffle(pos); h = len(pos) // 2; obs[i, pos[h:]] = 1; hid[i, pos[:h]] = 1; keep.append(i)
    return obs[keep], hid[keep]
def ev(S, obs, hid, freq, k=20):
    S = S.copy(); S[obs > 0] = -np.inf; top = np.argsort(-S, axis=1)[:, :k]
    hit = np.zeros_like(hid); np.put_along_axis(hit, top, 1, axis=1); hit *= hid
    tail = freq < 20; th, tk = hid[:, tail], hit[:, tail]; m = th.sum(1) > 0
    return (hit.sum(1) / hid.sum(1)).mean(), (tk[m].sum(1) / th[m].sum(1)).mean()
def zs(S): return (S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-9)
def model(Xtr, obs, w):
    B = ease_B(Xtr); freq = Xtr.sum(0) + 1
    return zs(obs @ B) + w[0] * zs(obs @ Stxt) + w[1] * zs(obs @ H) - w[2] * np.log(freq)[None, :]
grid = [(a, b, g) for a in (0, .2, .5) for b in (0, .2, .5) for g in (0, .1, .2)]
out = collections.defaultdict(list)
for seed in range(3):
    idx = list(range(len(R))); random.Random(seed).shuffle(idx); c = int(.8 * len(idx)); tr, te = np.array(idx[:c]), np.array(idx[c:])
    v = int(.9 * len(tr)); trn, val = tr[:v], tr[v:]
    ov, hv = fold(X[val], seed + 100); fv = X[trn].sum(0)
    vals = {w: ev(model(X[trn], ov, w), ov, hv, fv) for w in grid}
    base = vals[(0, 0, 0)][0]
    w_all = max(grid, key=lambda w: vals[w][0])
    w_tail = max([w for w in grid if vals[w][0] >= base - 0.01], key=lambda w: vals[w][1])
    obs, hid = fold(X[te], seed); f = X[tr].sum(0)
    out['EASE'].append(ev(model(X[tr], obs, (0, 0, 0)), obs, hid, f))
    out['val best overall'].append(ev(model(X[tr], obs, w_all), obs, hid, f))
    out['val tail, <=0.01 loss'].append(ev(model(X[tr], obs, w_tail), obs, hid, f))
for k, v in out.items(): print(k, 'Recall@20 %.3f  tail Recall@20 %.3f' % tuple(np.mean(v, 0)))
