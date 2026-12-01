"""v2 simple baselines that the v1 registry lacks.

RP3beta   Paudel et al. 2017 (TiiS). Two-step random walk item -> report -> item with transition
          probabilities raised to alpha, target popularity divided by c_j^beta. One of the most consistent
          tuned baselines in the SIGIR 2025 reproducibility study of Shehzad, Ferrari Dacrema and Jannach.
hier_rule Recommend parent, child and sibling techniques of the observed ones (x . K_hier), with training
          popularity as a tie-break. Tests whether the knowledge gain is only the hierarchy rule (v1 E13).
"""
from __future__ import annotations

import numpy as np


def rp3beta(X, alpha=1.0, beta=0.5):
    nu = X.sum(1, keepdims=True)
    ni = X.sum(0, keepdims=True)
    Pui = np.divide(X, nu, out=np.zeros_like(X, dtype=np.float64), where=nu > 0)
    Piu = np.divide(X, ni, out=np.zeros_like(X, dtype=np.float64), where=ni > 0).T
    if alpha != 1.0:
        Pui, Piu = np.power(Pui, alpha), np.power(Piu, alpha)
    W = Piu @ Pui
    pop = np.maximum(X.sum(0), 1.0)
    W = W / np.power(pop, beta)[None, :]
    np.fill_diagonal(W, 0.0)
    return W


def hier_rule(Khier, freq, eps=1e-3):
    """Item-item matrix whose scores are the hierarchy count plus a small popularity tie-break that is added
    at scoring time (see dev.score_item)."""
    return Khier.copy(), eps * np.log1p(freq)


def rp3beta_k(X, Pk, alpha=1.0, beta=0.5, rho=0.0):
    """Knowledge-augmented RP3beta (v2 dev idea, 2026-11-28). The item-to-item transition is a mixture of the
    two-step walk through reports and one step on the knowledge graph Pk (row-stochastic), then the target
    popularity penalty c_j^-beta. rho = 0 gives RP3beta."""
    nu = X.sum(1, keepdims=True)
    ni = X.sum(0, keepdims=True)
    Pui = np.divide(X, nu, out=np.zeros_like(X, dtype=np.float64), where=nu > 0)
    Piu = np.divide(X, ni, out=np.zeros_like(X, dtype=np.float64), where=ni > 0).T
    if alpha != 1.0:
        Pui, Piu = np.power(Pui, alpha), np.power(Piu, alpha)
    W = Piu @ Pui
    if rho:   # knowledge step scaled to each row's walk mass, so rho = 0 is exactly RP3beta for any alpha
        r = W.sum(1, keepdims=True)
        W = (1 - rho) * W + rho * np.where(r > 0, r, 1.0) * Pk
    pop = np.maximum(X.sum(0), 1.0)
    W = W / np.power(pop, beta)[None, :]
    np.fill_diagonal(W, 0.0)
    return W
