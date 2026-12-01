"""v2. Column-wise knowledge-prior linear autoencoder (KP-LAE) and the closed-form family it contains.

For every target column j

    min_b ||W^(1/2) (x_j - X b)||^2 + lam ||b||^2 + d_j ||b||^2 + mu_j ||b - p_j||^2 + nu_j ||X b - X q_j||^2
    s.t. b_j = 0

with W = diag(n_u^-beta) (DAN user weights, beta = 0 gives plain EASE) and d_j the DLAE dropout ridge
p/(1-p) * c_j (EDLAE, applied as a per-row ridge d_i on b_i, as in DAN's EASE_DAN code).
The stationarity condition is

    A_j b = r_j - eta e_j,   A_j = (1 + nu_j) G + diag(lam + d) + mu_j I,   r_j = G e_j + mu_j p_j + nu_j G q_j,

G = X^T W X, and eta makes b_j = 0. One eigendecomposition gives every column in O(n^2).

Special cases (checked in tests/test_v2.py)
  EASE      mu = nu = 0, beta = 0, d = 0
  KR-EASE   mu_j = mu, nu = 0, P = text + hierarchy prior (v1)
  L3AE      mu_j = mu, nu = 0, P = EASE run on the Gram matrix of item text embeddings (Moon et al., CIKM 2025)
  gate      mu_j = mu * (1 + log(1 + f_j))^-g  (TailSpec-EASE style popularity gate, arXiv 2609.26143)
  MARec     mu = 0, nu_j = a * h(f_j), Q = smoothed metadata cosine (Monteil et al., RecSys 2024, our reading
            of their Eq. 8 with the item weights kept per column)
  DAN       beta > 0 and the item power rescaling B_ij * c_i^a / c_j^a (Park et al., SIGIR 2025, as in their
            EASE_DAN code, with c + 1 so that zero-frequency items stay finite)
"""
from __future__ import annotations

import numpy as np


def gram(X, beta=0.0):
    if beta:
        nu = X.sum(1)
        w = np.where(nu > 0, np.power(np.maximum(nu, 1.0), -beta), 0.0)
        return X.T @ (X * w[:, None])
    return X.T @ X


def solve(G, lam, mu=None, P=None, nu=None, Q=None, ridge=None, missing=None):
    """Column-wise closed form. mu, nu. scalar or (n,) arrays. ridge. optional (n,) extra diagonal ridge.
    missing. optional (n,) bool, items never observed in the fit matrix. Their reconstruction term is dropped
    (an unobserved column is unknown, not a column of zeros), which leaves lam|b|^2 + mu_j|b - p_j|^2 and so
    b_j = mu_j / (lam + mu_j) p_j (missing-not-zero, v2 2026-11-28).
    Returns B (n, n) with zero diagonal, B[:, j] is the weight vector of target item j."""
    n = G.shape[0]
    mu = np.zeros(n) if mu is None else np.broadcast_to(np.asarray(mu, dtype=np.float64), (n,))
    nu = np.zeros(n) if nu is None else np.broadcast_to(np.asarray(nu, dtype=np.float64), (n,))
    base = lam + (np.zeros(n) if ridge is None else ridge)
    R = G.copy()
    if P is not None and mu.any():
        R += P * mu[None, :]
    if Q is not None and nu.any():
        R += (G @ Q) * nu[None, :]
    if nu.any():
        if ridge is not None and np.ptp(base) > 0:
            raise ValueError("nu > 0 needs a scalar ridge (G and diag(ridge) do not share eigenvectors)")
        lv, V = np.linalg.eigh(G)
        D = (1.0 + nu)[None, :] * lv[:, None] + base[0] + mu[None, :]
    else:
        lv, V = np.linalg.eigh(G + np.diag(base))
        D = lv[:, None] + mu[None, :]
    Ainv_r = V @ ((V.T @ R) / D)            # column j = A_j^-1 r_j
    Ainv_e = V @ (V.T / D)                  # column j = A_j^-1 e_j
    eta = np.diag(Ainv_r) / np.diag(Ainv_e)
    B = Ainv_r - Ainv_e * eta[None, :]
    if missing is not None and missing.any() and P is not None:
        kappa = mu / (lam + mu)
        B[:, missing] = P[:, missing] * kappa[missing][None, :]
    np.fill_diagonal(B, 0.0)
    return B


def dan_rescale(B, freq, a):
    """DAN item-adaptive normalisation of the learned weights (EASE_DAN code, W = B * c_i^a / c_j^a)."""
    if not a:
        return B
    c = freq + 1.0
    return B * np.power(c, a)[:, None] * np.power(c, -a)[None, :]


def gate(freq, g):
    """TailSpec-style popularity gate (1 + log(1 + f))^-g. g = 0 gives 1 everywhere."""
    return np.power(1.0 + np.log1p(freq), -g) if g else np.ones_like(freq, dtype=np.float64)


def marec_weight(freq, slope, pct=10.0):
    """MARec step-linear item weight h(r) = k (p - r) for r <= p, 0 otherwise, k = slope / p,
    p = the pct-th percentile of item counts (their experiments use the 10th percentile)."""
    p = max(np.percentile(freq, pct), 1.0)
    return np.where(freq <= p, slope / p * (p - freq), 0.0)


def ease_on_gram(GF, reg):
    """L3AE phase 1. EASE on a Gram matrix (here of item text embeddings), zero diagonal."""
    Pm = np.linalg.inv(GF + reg * np.eye(len(GF)))
    C = Pm / (-np.diag(Pm))[None, :]
    np.fill_diagonal(C, 0.0)
    return C


def smoothed_cosine(Z, delta):
    """MARec Eq. 3. z_i.z_j / (|z_i| |z_j| + delta), zero diagonal."""
    nz = np.linalg.norm(Z, axis=1)
    K = (Z @ Z.T) / (nz[:, None] * nz[None, :] + delta)
    np.fill_diagonal(K, 0.0)
    return K
