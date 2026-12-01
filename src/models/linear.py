"""Item-item linear models. Each `fit_*` returns an (n, n) item weight matrix B so
that scores are S = obs @ B. `score` applies the optional row z-scoring and the
popularity correction of section 5.4.
"""
from __future__ import annotations

import numpy as np


def fit_pop(X):
    """Frequency baseline expressed as a score vector (returned as (n,))."""
    return X.sum(0)


def fit_iknn(X):
    C = X.T @ X
    d = np.sqrt(np.diag(C)) + 1e-9
    Sim = C / d[:, None] / d[None, :]
    np.fill_diagonal(Sim, 0.0)
    return Sim


def fit_ease(X, lam=200.0):
    n = X.shape[1]
    P = np.linalg.inv(X.T @ X + lam * np.eye(n))
    B = -P / np.diag(P)[None, :]
    np.fill_diagonal(B, 0.0)
    return B


def fit_krease(X, lam=200.0, mu=0.0, P=None):
    """argmin_B ||X - XB||^2 + lam ||B||^2 + mu ||B - P||^2  s.t. diag(B) = 0.

    Stationarity with Lagrange multipliers L (diagonal):
        (G + (lam+mu) I) B = G + mu P - L,   G = X^T X
    => B = Bh - Q L,  Q = (G + (lam+mu) I)^-1,  Bh = Q (G + mu P)
    diag(B) = 0  =>  L_jj = Bh_jj / Q_jj.
    """
    n = X.shape[1]
    G = X.T @ X
    if P is None or mu == 0:
        P = np.zeros((n, n))
    Q = np.linalg.inv(G + (lam + mu) * np.eye(n))
    Bh = Q @ (G + mu * P)
    B = Bh - Q * (np.diag(Bh) / np.diag(Q))[None, :]
    np.fill_diagonal(B, 0.0)  # exact zero (it is already ~1e-16)
    return B


def cold_columns(B, P, cold, form, alpha):
    """Post hoc cold-start extension of KR-EASE (P4, designed on dev seeds 0 to 2, 11/19).
    cold. (n,) bool, techniques with no training occurrence. Warm columns are left unchanged.
      scale  B[:, c] *= alpha
      prop   B[:, c] = alpha * B[:, warm] @ Pc, Pc = P[warm, c] with columns normalised to sum 1,
             i.e. a cold column is the knowledge-weighted average of its warm neighbours' columns.
    """
    B = B.copy()
    if not cold.any():
        return B
    warm = ~cold
    if form == "scale":
        B[:, cold] *= alpha
    elif form == "prop":
        Pc = P[np.ix_(warm, cold)]
        Pc = Pc / np.maximum(Pc.sum(0, keepdims=True), 1e-12)
        B[:, cold] = alpha * (B[:, warm] @ Pc)
        np.fill_diagonal(B, 0.0)
    else:
        raise ValueError(form)
    return B


def zscore_rows(S):
    return (S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-9)


def score(obs, B, freq=None, gamma=0.0, z=True):
    """S = obs @ B (or broadcast of a popularity vector), row z-scored, minus
    gamma * log(freq + 1). z=True follows krease_check.py so that gamma is on a
    comparable scale across models."""
    S = np.tile(B, (len(obs), 1)) if B.ndim == 1 else obs @ B
    if z:
        S = zscore_rows(S)
    if gamma:
        S = S - gamma * np.log(freq + 1.0)[None, :]
    return S
