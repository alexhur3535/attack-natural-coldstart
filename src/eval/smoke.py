"""Dev smoke run on one dev seed. All protocols, pop / iknn / EASE / KR-EASE(fixed hp).
Not a result. Dev seeds 0-2 only."""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
from src.data import dataset
from src.knowledge import stix, matrices as KM
from src.eval import protocols as P, metrics as M
from src.models import linear as L

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
assert seed in (0, 1, 2), "smoke runs use dev seeds only"
ds, att = dataset.load(), stix.load()
Pm = KM.prior({"txt": KM.k_txt(ds.techs, att), "hier": KM.k_hier(ds.techs)}, {"txt": 1, "hier": 1})
early = P.early_mask(ds.techs, {t: att.tactics(t) for t in ds.techs}, att.tactic_order)
print("early-tactic techniques", int(early.sum()), "of", ds.n)
sizes = np.bincount(np.unique(ds.comp, return_inverse=True)[1])
print("URL groups", len(sizes), "largest", sorted(sizes)[-5:], "singletons", int((sizes == 1).sum()))
splits = [P.p0(ds.X, seed), P.p1(ds.X, seed), P.p2(ds.X, ds.comp, seed), P.p3(ds.X, early, seed), P.p4(ds.X, seed)]
for s in splits:
    t0 = time.time()
    f, Xf = s.test, s.Xfit
    freq = Xf.sum(0)
    models = {"pop": L.fit_pop(Xf), "iknn": L.fit_iknn(Xf), "ease": L.fit_ease(Xf, 200.0),
              "krease(mu200,g.3)": L.fit_krease(Xf, 200.0, 200.0, Pm)}
    extra = {k: v for k, v in s.meta.items() if k in ("n_groups", "max_group")}
    print(f"== {s.name} seed {seed} test reports {len(f.rows)} fit rows {len(Xf)} {extra}")
    for name, B in models.items():
        g = 0.3 if name.startswith("krease") else 0.0
        S = L.score(f.obs, B, freq, g)
        modes = [(True, "stable")] + ([(False, "pessimistic")] if s.name == "P0" else [])
        for excl, ties in modes:
            r = M.evaluate(S, f, freq, exclude_obs=excl, ties=ties)
            tag = "" if excl else " [TIE-style]"
            print(f"  {name:18s}{tag} n={r['n_reports']} R@10 {r['R@10']:.3f} R@20 {r['R@20']:.3f} R@50 {r['R@50']:.3f} "
                  f"NDCG@20 {r['NDCG@20']:.3f} tail<20 {r['tailR@20<20']:.3f} (n {r['n_tail<20']}) tail<5 {r['tailR@20<5']:.3f} "
                  f"Cov {r['Cov@20']:.3f} AvgPop {r['AvgPop@20']:.0f}")
    print(f"  ({time.time() - t0:.1f}s)")
