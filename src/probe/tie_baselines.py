# src/probe/tie_baselines.py  (빈도, item-kNN, EASE를 보고서 단위와 출처 분리로)
import json, re, sys, random, numpy as np, collections
R = json.load(open(sys.argv[1]))['reports']
techs = sorted({t for r in R for t in r['mitre_techniques']}); T = {t: i for i, t in enumerate(techs)}; n = len(techs)
X = np.zeros((len(R), n), dtype=np.float32)
for u, r in enumerate(R):
    for t in r['mitre_techniques']: X[u, T[t]] = 1
def nu(u):
    u = u.strip().lower(); u = re.sub(r'^https?://(www\.)?', '', u); return u.split('#')[0].split('?')[0].rstrip('/')
parent = list(range(len(R)))
def f(a):
    while parent[a] != a: parent[a] = parent[parent[a]]; a = parent[a]
    return a
seen = {}
for u, r in enumerate(R):
    for ref in r['references']:
        k = nu(ref.get('url', ''))
        if not k: continue
        if k in seen: parent[f(u)] = f(seen[k])
        else: seen[k] = u
comp = np.array([f(u) for u in range(len(R))])
def split(mode, seed):
    rng = random.Random(seed)
    if mode == 'report':
        idx = list(range(len(R))); rng.shuffle(idx); c = int(.8 * len(idx)); return np.array(idx[:c]), np.array(idx[c:])
    cs = sorted(set(comp)); rng.shuffle(cs); tr, te, cnt = [], [], 0
    members = collections.defaultdict(list)
    for u, c in enumerate(comp): members[c].append(u)
    for c in cs:
        (tr if cnt < .8 * len(R) else te).extend(members[c]); cnt += len(members[c])
    return np.array(tr), np.array(te)
def fold(Xte, seed):
    rng = np.random.default_rng(seed); obs = np.zeros_like(Xte); hid = np.zeros_like(Xte); keep = []
    for i, row in enumerate(Xte):
        pos = np.flatnonzero(row)
        if len(pos) < 2: continue
        rng.shuffle(pos); h = len(pos) // 2
        obs[i, pos[h:]] = 1; hid[i, pos[:h]] = 1; keep.append(i)
    return obs[keep], hid[keep]
def evaluate(S, obs, hid, k=20):
    S = S.copy(); S[obs > 0] = -np.inf
    top = np.argsort(-S, axis=1)[:, :k]
    hits = np.take_along_axis(hid, top, axis=1)
    rec = (hits.sum(1) / hid.sum(1)).mean()
    disc = 1 / np.log2(np.arange(2, k + 2))
    dcg = (hits * disc).sum(1); idcg = np.array([disc[:min(int(h), k)].sum() for h in hid.sum(1)])
    return rec, (dcg / idcg).mean()
def pop(Xtr, obs): return np.tile(Xtr.sum(0), (len(obs), 1))
def iknn(Xtr, obs):
    C = Xtr.T @ Xtr; d = np.sqrt(np.diag(C)) + 1e-9; Sim = C / d[:, None] / d[None, :]; np.fill_diagonal(Sim, 0); return obs @ Sim
def ease(Xtr, obs, lam=200.0):
    G = Xtr.T @ Xtr + lam * np.eye(n); P = np.linalg.inv(G); B = -P / np.diag(P)[None, :]; np.fill_diagonal(B, 0); return obs @ B
res = collections.defaultdict(list)
for mode in ('report', 'source'):
    for seed in range(3):
        tr, te = split(mode, seed); obs, hid = fold(X[te], seed)
        for name, m in (('pop', pop), ('iknn', iknn), ('ease', ease)):
            res[(mode, name)].append(evaluate(m(X[tr], obs), obs, hid))
for k, v in res.items(): print(k, 'Recall@20 %.3f  NDCG@20 %.3f' % tuple(np.mean(v, 0)))
