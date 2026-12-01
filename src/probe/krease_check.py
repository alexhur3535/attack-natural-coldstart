import json, re, sys, random, numpy as np, collections
from sklearn.feature_extraction.text import TfidfVectorizer
R = json.load(open(sys.argv[1]))['reports']; objs = json.load(open(sys.argv[2]))['objects']
techs = sorted({t for r in R for t in r['mitre_techniques']}); T = {t: i for i, t in enumerate(techs)}; n = len(techs)
X = np.zeros((len(R), n), dtype=np.float64)
for u, r in enumerate(R):
    for t in r['mitre_techniques']: X[u, T[t]] = 1
desc = {}
for o in objs:
    if o.get('type') == 'attack-pattern' and not o.get('revoked'):
        tid = next((r['external_id'] for r in o.get('external_references', []) if r.get('source_name') == 'mitre-attack'), None)
        if tid in T: desc[tid] = o.get('name', '') + '. ' + re.sub(r'\(Citation:[^)]*\)', ' ', o.get('description', ''))
V = TfidfVectorizer(stop_words='english', sublinear_tf=True, min_df=2).fit_transform([desc.get(t, t) for t in techs])
St = (V @ V.T).toarray(); np.fill_diagonal(St, 0)
par = {t: t.split('.')[0] for t in techs}
H = np.array([[1.0 if i != j and par[a] == par[b] else 0.0 for j, b in enumerate(techs)] for i, a in enumerate(techs)])
def topk_rownorm(K, k=50):
    K = K.copy()
    for i in range(n):
        if (K[i] > 0).sum() > k: K[i, np.argsort(K[i])[:-k]] = 0
    s = K.sum(1, keepdims=True); return np.divide(K, s, out=np.zeros_like(K), where=s > 0)
P0 = 0.5 * topk_rownorm(St) + 0.5 * topk_rownorm(H)
def krease(Xtr, lam, mu, P):
    XtX = Xtr.T @ Xtr; Q = np.linalg.inv(XtX + (lam + mu) * np.eye(n)); Bh = Q @ (XtX + mu * P)
    return Bh - Q * (np.diag(Bh) / np.diag(Q))[None, :]
# unit check: mu=0 equals EASE
Xs = X[:2000]; Pe = np.linalg.inv(Xs.T @ Xs + 200 * np.eye(n)); Be = -Pe / np.diag(Pe)[None, :]; np.fill_diagonal(Be, 0)
Bk = krease(Xs, 200, 0, P0); print('mu=0 max|KR-EASE - EASE| = %.2e, max|diag| = %.2e' % (np.abs(Bk - Be).max(), np.abs(np.diag(Bk)).max()))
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
def score(Xtr, obs, lam, mu, g):
    S = obs @ krease(Xtr, lam, mu, P0); S = (S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-9)
    return S - g * np.log(Xtr.sum(0) + 1)[None, :]
grid = [(lam, mu, g) for lam in (200,) for mu in (0, 50, 200, 500, 1000) for g in (0, .1, .2, .3)]
out = collections.defaultdict(list)
for seed in range(3):
    idx = list(range(len(R))); random.Random(seed).shuffle(idx); c = int(.8 * len(idx)); tr, te = np.array(idx[:c]), np.array(idx[c:])
    v = int(.9 * len(tr)); trn, val = tr[:v], tr[v:]; ov, hv = fold(X[val], seed + 100)
    vals = {w: ev(score(X[trn], ov, *w), ov, hv, X[trn].sum(0)) for w in grid}
    base = vals[(200, 0, 0)][0]
    w_all = max(grid, key=lambda w: vals[w][0]); w_tail = max([w for w in grid if vals[w][0] >= base - .01], key=lambda w: vals[w][1])
    obs, hid = fold(X[te], seed); f = X[tr].sum(0)
    for name, w in (('EASE', (200, 0, 0)), ('KR-EASE val overall', w_all), ('KR-EASE val tail', w_tail)):
        out[name].append(ev(score(X[tr], obs, *w), obs, hid, f))
    print('seed', seed, 'w_all', w_all, 'w_tail', w_tail)
for k, v in out.items(): print(f'{k:22s} Recall@20 %.3f  tail Recall@20 %.3f' % tuple(np.mean(v, 0)))
