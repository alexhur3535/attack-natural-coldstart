"""Dev seeds 0-2, VALIDATION only. Selection-rule view (overall, tail with loss <= 0.01) of KR-EASE (100 cfg) and score fusion (lam 200, beta x gamma) with P_th vs directional P (strict forward, backward and same-tactic weight alpha, row mass kept). usage. bin/py src/eval/dir_dev_select.py"""
import sys, numpy as np, itertools
from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.eval import common as C, metrics as M
from src.models import linear as L
P0 = C.priors(None, ["th"])["th"]
ds, att = C.data(), C.attack()
order = {t: i for i, t in enumerate(att.tactic_order)}
pos = np.array([min([order[x] for x in att.tactics(t) if x in order], default=-1) for t in ds.techs])
def directional(P, a):
    W = np.where(pos[None,:] > pos[:,None], 1.0, a); W[pos<0,:]=1; W[:,pos<0]=1
    Q = P*W; s = Q.sum(1,keepdims=True); return np.divide(Q*P.sum(1,keepdims=True),s,out=np.zeros_like(Q),where=s>0)
Ps = {"P0": P0, "d0": directional(P0,0.0), "d.25": directional(P0,0.25)}
for proto in ("P3","P1"):
  for seed in (0,1,2):
    s = C.split(proto, seed); f = s.Xtr.sum(0); lf = np.log(f+1)[None,:]
    def ev(S):
        r = M.evaluate(S, s.val, f, exclude_obs=True, ties="stable"); return r["R@20"], r["tailR@20<20"]
    for nm, P in Ps.items():
        kr, fu = [], []
        for lam, mu in itertools.product([50.,100.,200.,500.,1000.],[0.,10.,50.,100.,500.]):
            B = L.fit_krease(s.Xtr, lam, mu, P); Z = L.zscore_rows(s.val.obs @ B)
            for g in (0,.05,.1,.2): kr.append(ev(Z - g*lf))
        Ze = L.zscore_rows(s.val.obs @ L.fit_ease(s.Xtr, 200.)); Zp = L.zscore_rows(s.val.obs @ P)
        for b, g in itertools.product([0.,.05,.1,.2,.3,.5,1.],[0,.05,.1,.2]): fu.append(ev(Ze + b*Zp - g*lf))
        def sel(rows):
            best = max(r[0] for r in rows); ok = [r for r in rows if r[0] >= best-0.01]
            o = max(rows, key=lambda r: r[0]); t = max(ok, key=lambda r: (r[1], r[0])); return o, t
        (ko, kt), (fo, ft) = sel(kr), sel(fu)
        print(f"{proto} s{seed} {nm:5s} KR overall {ko[0]:.3f}/{ko[1]:.3f} tail {kt[0]:.3f}/{kt[1]:.3f} | FUS overall {fo[0]:.3f}/{fo[1]:.3f} tail {ft[0]:.3f}/{ft[1]:.3f}", flush=True)
