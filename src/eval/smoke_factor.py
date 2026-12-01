"""Dev smoke for B4/B5 on P0 and P1, dev seed only. Not a result."""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
from src.data import dataset
from src.eval import protocols as P, metrics as M
from src.models import factor as F

seed = int(sys.argv[1]); assert seed in (0, 1, 2)
bpr_epochs = int(sys.argv[2]) if len(sys.argv) > 2 else 5
ds = dataset.load()

def show(tag, S, fold, freq, p0=False):
    for excl, ties in ([(True, "stable")] + ([(False, "pessimistic")] if p0 else [])):
        r = M.evaluate(S, fold, freq, exclude_obs=excl, ties=ties)
        print(f"  {tag:28s}{'' if excl else ' [TIE-style]':12s} R@10 {r['R@10']:.3f} R@20 {r['R@20']:.3f} R@50 {r['R@50']:.3f} "
              f"NDCG@20 {r['NDCG@20']:.3f} tail<20 {r['tailR@20<20']:.3f} Cov {r['Cov@20']:.3f}", flush=True)

s0 = P.p0(ds.X, seed); f0 = s0.test; freq0 = s0.Xtr.sum(0)
print("== P0 (transductive, TIE eval)")
for name, kw in (("tie_wals k4 reg1e-5", dict(variant="tie_wals", k=4, reg=1e-5)),
                 ("wmf k32 a10 reg1", dict(variant="wmf", k=32, alpha=10.0, reg=1.0))):
    t = time.time(); U, V = F.fit_als(s0.Xtr, epochs=25, seed=seed, **kw)
    show(f"{name} ({time.time()-t:.0f}s)", (U @ V.T)[f0.rows], f0, freq0, p0=True)
t = time.time(); U, V = F.fit_bpr(s0.Xtr, k=16, lr=0.02, reg=0.01, epochs=bpr_epochs, seed=seed)
show(f"bpr k16 ep{bpr_epochs} ({time.time()-t:.0f}s)", (U @ V.T)[f0.rows], f0, freq0, p0=True)

s1 = P.p1(ds.X, seed); f1 = s1.test; freq1 = s1.Xfit.sum(0)
print("== P1 (fold-in for unseen reports)")
for name, kw in (("tie_wals k4 reg1e-5", dict(variant="tie_wals", k=4, reg=1e-5)),
                 ("wmf k32 a10 reg1", dict(variant="wmf", k=32, alpha=10.0, reg=1.0))):
    U, V = F.fit_als(s1.Xfit, epochs=25, seed=seed, **kw)
    E = F.foldin_als(V, f1.obs, kw["reg"], kw["variant"], kw.get("alpha"))
    show(name, E @ V.T, f1, freq1)
t = time.time(); U, V = F.fit_bpr(s1.Xfit, k=16, lr=0.02, reg=0.01, epochs=bpr_epochs, seed=seed)
E = F.foldin_bpr(V, f1.obs, lr=0.02, reg=0.01, epochs=100, seed=seed)
show(f"bpr k16 ep{bpr_epochs} ({time.time()-t:.0f}s)", E @ V.T, f1, freq1)
