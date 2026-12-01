"""Dev smoke for B6 Mult-VAE and B7 LightGCN on P0 and P1, dev seed only. Not a result.
usage. bin/py src/eval/smoke_neural.py <dev seed> [multvae_epochs] [lightgcn_epochs]"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.data import dataset  # noqa: E402
from src.eval import protocols as P, metrics as M  # noqa: E402
from src.models import neural as N  # noqa: E402

seed = int(sys.argv[1]); assert seed in (0, 1, 2)
ve = int(sys.argv[2]) if len(sys.argv) > 2 else 200
ge = int(sys.argv[3]) if len(sys.argv) > 3 else 300
ds = dataset.load()


def show(tag, S, fold, freq, p0=False):
    for excl, ties in ([(True, "stable")] + ([(False, "pessimistic")] if p0 else [])):
        r = M.evaluate(S, fold, freq, exclude_obs=excl, ties=ties)
        print(f"  {tag:30s}{'' if excl else ' [TIE-style]':12s} R@20 {r['R@20']:.3f} R@50 {r['R@50']:.3f} "
              f"NDCG@20 {r['NDCG@20']:.3f} tail<20 {r['tailR@20<20']:.3f} Cov {r['Cov@20']:.3f}", flush=True)


for proto in ("P0", "P1"):
    s = P.p0(ds.X, seed) if proto == "P0" else P.p1(ds.X, seed)
    f, Xf = s.test, s.Xfit
    freq = Xf.sum(0)
    print(f"== {proto}")
    t = time.time(); st = N.fit_multvae(Xf, latent=200, beta=0.2, epochs=ve, seed=seed)
    show(f"multvae l200 b0.2 ep{ve} ({time.time()-t:.0f}s)", N.score_multvae(st, f.obs), f, freq, proto == "P0")
    t = time.time(); st = N.fit_lightgcn(Xf, layers=3, reg=1e-4, epochs=ge, seed=seed)
    E = st["U"][f.rows] if proto == "P0" else N.foldin_lightgcn(st, f.obs)
    show(f"lightgcn L3 ep{ge} ({time.time()-t:.0f}s)", E @ st["I"].T, f, freq, proto == "P0")
    if proto == "P0":   # inductive fold-in on the same rows, as a check of the fold-in rule
        show("lightgcn L3 fold-in on P0 rows", N.foldin_lightgcn(st, f.obs) @ st["I"].T, f, freq, True)
