"""Model registry. Each model has a hyperparameter grid (<= 20 configs for baselines,
handoff section 7) and a common fit/score interface.

fit(X, hp, ctx) -> state ;  score(state, fold, ctx, transductive) -> S (m x n)
ctx carries seed, device, knowledge prior P, training frequency.
Scores are row z-scored and then reduced by gamma * log(freq + 1) when gamma is set
(section 5.4). Row z-scoring does not change rankings when gamma = 0.
"""
from __future__ import annotations

import itertools

import numpy as np

from src.models import linear as L
from src.models import factor as F
from src.models import neural as N


def _grid(**axes):
    keys = list(axes)
    return [dict(zip(keys, v)) for v in itertools.product(*axes.values())]


def _item_score(B, fold, ctx, hp):
    return L.score(fold.obs, B, ctx["freq"], hp.get("gamma", 0.0))


class ItemModel:
    def __init__(self, name, grid, fitter):
        self.name, self.grid, self._fit = name, grid, fitter

    def fit(self, X, hp, ctx):
        return self._fit(X, hp, ctx)

    def score(self, B, fold, ctx, hp, transductive=False):
        return _item_score(B, fold, ctx, hp)


class FusionModel:
    """Score-level fusion baseline (added 11/20 after an external review, pre-registered in the audit log).
    S = z(obs @ B_EASE(lam)) + beta * z(obs @ P) - gamma * log(freq + 1).
    lam is not tuned here. tune.py fills it with the validation-selected EASE lam of the same protocol
    and seed, so only beta and gamma are searched (20 configs, handoff section 7 budget)."""
    def __init__(self, name, grid, P):
        self.name, self.grid, self.P = name, grid, P

    def fit(self, X, hp, ctx):
        return L.fit_ease(X, hp["lam"])

    def score(self, B, fold, ctx, hp, transductive=False):
        S = L.zscore_rows(fold.obs @ B) + hp["beta"] * L.zscore_rows(fold.obs @ self.P)
        g = hp.get("gamma", 0.0)
        return S - g * np.log(ctx["freq"] + 1.0)[None, :] if g else S


class FactorModel:
    def __init__(self, name, grid, kind):
        self.name, self.grid, self.kind = name, grid, kind

    def fit(self, X, hp, ctx):
        if self.kind == "bpr":
            return F.fit_bpr(X, k=hp["k"], lr=hp["lr"], reg=hp["reg"], epochs=hp["epochs"],
                             seed=ctx["seed"], device=ctx.get("device", "/GPU:0"))
        dev = ctx.get("device") if self.kind == "wmf" else None   # tie_wals stays on CPU (fast)
        return F.fit_als(X, k=hp["k"], reg=hp["reg"], epochs=hp.get("epochs", 25),
                         variant=self.kind, alpha=hp.get("alpha"), seed=ctx["seed"], device=dev)

    def score(self, UV, fold, ctx, hp, transductive=False):
        U, V = UV
        if transductive:   # P0. reports were rows of the training matrix
            E = U[fold.rows]
        elif self.kind == "bpr":
            E = F.foldin_bpr(V, fold.obs, lr=hp["lr"], reg=hp["reg"], epochs=100,
                             seed=ctx["seed"], device=ctx.get("device", "/GPU:0"))
        else:
            dev = ctx.get("device") if self.kind == "wmf" else None
            E = F.foldin_als(V, fold.obs, hp["reg"], self.kind, hp.get("alpha"), device=dev)
        S = L.zscore_rows(E @ V.T)
        g = hp.get("gamma", 0.0)
        return S - g * np.log(ctx["freq"] + 1.0)[None, :] if g else S


class NeuralModel:
    """B6 Mult-VAE and B7 LightGCN (src/models/neural.py)."""
    def __init__(self, name, grid, kind):
        self.name, self.grid, self.kind = name, grid, kind

    def fit(self, X, hp, ctx):
        dev = ctx.get("device", "/GPU:0")
        if self.kind == "multvae":
            return N.fit_multvae(X, latent=hp["latent"], beta=hp["beta"], epochs=hp["epochs"],
                                 seed=ctx["seed"], device=dev)
        return N.fit_lightgcn(X, layers=hp["layers"], reg=hp["reg"], epochs=hp["epochs"],
                              seed=ctx["seed"], device=dev)

    def score(self, st, fold, ctx, hp, transductive=False):
        if self.kind == "multvae":     # encoder input is the observed items in every protocol
            S = N.score_multvae(st, fold.obs)
        else:
            E = st["U"][fold.rows] if transductive else N.foldin_lightgcn(st, fold.obs)
            S = E @ st["I"].T
        S = L.zscore_rows(S)
        g = hp.get("gamma", 0.0)
        return S - g * np.log(ctx["freq"] + 1.0)[None, :] if g else S


def build(prior=None, protocol=None):
    """prior. dict name -> (n x n) prior matrix P for KR-EASE variants.
    protocol. only changes the wmf grid on P3 (see the comment there)."""
    reg = {
        "pop": ItemModel("pop", [{}], lambda X, hp, ctx: L.fit_pop(X)),
        "iknn": ItemModel("iknn", [{}], lambda X, hp, ctx: L.fit_iknn(X)),
        "ease": ItemModel("ease", _grid(lam=[50.0, 100.0, 200.0, 500.0, 1000.0]),
                          lambda X, hp, ctx: L.fit_ease(X, hp["lam"])),
        # matched-ridge control (11/20, post hoc analysis). No grid. Its selected file is derived from the
        # locked krease_th selection (lam_eff = lam + mu, same gamma) by src/eval/make_ease_mr.py
        "ease_mr": ItemModel("ease_mr", [], lambda X, hp, ctx: L.fit_ease(X, hp["lam"])),
        # B9. EASE with post-hoc popularity correction only (no knowledge)
        "ease_pop": ItemModel("ease_pop", _grid(lam=[100.0, 200.0, 500.0, 1000.0],
                                                gamma=[0.0, 0.05, 0.1, 0.2, 0.3]),
                              lambda X, hp, ctx: L.fit_ease(X, hp["lam"])),
        # B4. TIE WALS port (TIE grid for k and reg; c has no effect in TIE's update)
        "tie_wals": FactorModel("tie_wals", _grid(k=[4, 8, 16, 32],
                                                  reg=[0.0, 1e-5, 1e-4, 1e-3, 1e-2]), "tie_wals"),
        # B4'. textbook weighted MF
        # 11/19 before any P3 test of wmf. P3 validation chose k=4 (lower edge) in 5/5 seeds with gap up
        # to 0.040, so on P3 the k axis is shifted down one step (20 configs kept), audit note.
        # P0 P1 P2 keep k {4, 8, 16, 32, 64}
        "wmf": FactorModel("wmf", _grid(k=[2, 4, 8, 16, 32] if protocol == "P3" else [4, 8, 16, 32, 64],
                                        alpha=[1.0, 5.0, 20.0, 50.0], reg=[1.0]), "wmf"),
        # B5. BPR (TIE objective and sampler, GPU mini-batch)
        # 11/18 before P1/P2 tests. grid shifted k {4,16,64} -> {16,64,128} (k=64 upper edge in
        # 5/5 seeds, k=4 never chosen), 18 configs kept (handoff budget 20), audit note. P0 used k {4,16,64}
        "bpr": FactorModel("bpr", _grid(k=[16, 64, 128], lr=[0.02, 0.05, 0.1],
                                        reg=[0.01], epochs=[20, 50]), "bpr"),
        # B6. Mult-VAE (hidden 600, dropout 0.5, Adam 1e-3, batch 500)
        # 11/18 before P1/P2 tests. beta {0.2,0.5,1} -> {0.05,0.1,0.2}, epochs {200,400} -> {400,800}
        # (beta 0.2 and epochs 400 chosen in 5/5 seeds), 18 configs kept, audit note.
        # P0 used latent {32,64,200} x beta {0.2,0.5,1} x epochs {200,400}
        # second shift 11/18 (still before P1/P2 tests). beta {0.05,0.1,0.2} -> {0.02,0.05,0.1},
        # epochs {400,800} -> {800,1600} (epochs 800 in 10/10 seeds, beta 0.05 in 4/5 on P1), audit note
        "multvae": NeuralModel("multvae", _grid(latent=[32, 64, 200], beta=[0.02, 0.05, 0.1],
                                                epochs=[800, 1600]), "multvae"),
        # B7. LightGCN (dim 64, Adam 1e-3, batch 2048)
        # 11/18 before P1/P2 tests. reg {1e-3,1e-2,1e-1} -> {1e-4,1e-3,1e-2} (1e-3 lower edge in
        # 4 to 5 of 5 seeds, 1e-1 never chosen), 18 configs kept, audit note. P0 used the old reg set
        "lightgcn": NeuralModel("lightgcn", _grid(layers=[2, 3, 4], reg=[1e-4, 1e-3, 1e-2],
                                                  epochs=[600, 1200]), "lightgcn"),
    }
    for pname, P in (prior or {}).items():
        name = f"krease_{pname}"
        reg[name] = ItemModel(
            name,
            _grid(lam=[50.0, 100.0, 200.0, 500.0, 1000.0], mu=[0.0, 10.0, 50.0, 100.0, 500.0],
                  gamma=[0.0, 0.05, 0.1, 0.2]),
            (lambda P_: (lambda X, hp, ctx: L.fit_krease(X, hp["lam"], hp["mu"], P_)))(P))
        # score-level fusion baseline (11/20). lam filled from the EASE selection by tune.py
        reg[f"fusion_{pname}"] = FusionModel(
            f"fusion_{pname}", _grid(beta=[0.1, 0.2, 0.3, 0.5, 1.0], gamma=[0.0, 0.05, 0.1, 0.2]), P)
        # E17 (11/21, post hoc, pre-registered). fusion with the KR-EASE budget, lam tuned too (100 configs)
        reg[f"fusion100_{pname}"] = FusionModel(
            f"fusion100_{pname}", _grid(lam=[50.0, 100.0, 200.0, 500.0, 1000.0], beta=[0.1, 0.2, 0.3, 0.5, 1.0],
                                        gamma=[0.0, 0.05, 0.1, 0.2]), P)
        # content-only reference for P4 (scores = obs @ P, no collaborative signal, no tuning)
        reg[f"content_{pname}"] = ItemModel(f"content_{pname}", [{}], (lambda P_: (lambda X, hp, ctx: P_))(P))
        # P4 cold-start extension (post hoc, 11/19). lam, mu, gamma come from the P1 selection of
        # krease_<prior>, alpha from the P4 validation fold (src/eval/tune_p4_cold.py)
        for form in ("prop", "scale"):
            reg[f"{name}@{form}"] = ItemModel(
                f"{name}@{form}", [],
                (lambda P_, f_: (lambda X, hp, ctx: L.cold_columns(
                    L.fit_krease(X, hp["lam"], hp["mu"], P_), P_, X.sum(0) == 0, f_, hp["alpha"])))(P, form))
    return reg


def refit_key(hp):
    """Hyperparameters that change the fitted state (gamma and the fusion weight beta only change scoring)."""
    return tuple(sorted((k, v) for k, v in hp.items() if k not in ("gamma", "beta")))
