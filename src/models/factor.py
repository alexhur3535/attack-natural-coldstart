"""Matrix factorisation baselines (B4 WMF, B5 BPR).

Portions are adapted from the MITRE CTID Technique Inference Engine
(https://github.com/center-for-threat-informed-defense/technique-inference-engine,
commit 9dae153, src/tie/recommender/{wals,bpr}_recommender.py), Apache License 2.0.
Changes. vectorised (batched solves, GPU mini-batch SGD), explicit RNG seeds, fold-in
for unseen reports applied to all rows at once.

Three variants
  tie_wals  faithful port of TIE's WalsRecommender update. In TIE the observed-item
            term in the normal equations is added with weight 1 (not alpha) and the
            right-hand side is unweighted, so the hyperparameter c has no effect.
  wmf       textbook weighted MF (Hu, Koren, Volinsky 2008) with confidence 1 + alpha*p.
  bpr       TIE's BPR objective, sampler (user prob ∝ n_u (n - n_u), positive uniform,
            negative uniform over unobserved) and SGD update, run as mini-batch SGD on
            GPU instead of TIE's batch size 1 Python loop. One epoch = m*n samples (TIE).
"""
from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------- ALS family
def _als_update(V, D, w_lhs, w_rhs, reg):
    """Solve for q factors given opposing factors V (p x k) and data D (p x q).
    A_i = V^T V + w_lhs * sum_{p: D[p,i]>0} v_p v_p^T + reg I,  rhs_i = w_rhs * V^T D[:, i]."""
    k = V.shape[1]
    VtV = V.T @ V
    outer = (V[:, :, None] * V[:, None, :]).reshape(len(V), k * k)   # p x k^2
    M = (D.T @ outer).reshape(D.shape[1], k, k)                       # BLAS matmul
    A = VtV[None] + w_lhs * M + reg * np.eye(k)[None]
    rhs = w_rhs * (D.T @ V)
    return np.linalg.solve(A, rhs[..., None])[..., 0]


def _als_update_tf(V, D, w_lhs, w_rhs, reg, device="/GPU:0"):
    """Same as _als_update, on GPU in float64."""
    import tensorflow as tf
    with tf.device(device):
        V_ = tf.constant(V, tf.float64)
        D_ = tf.constant(D, tf.float64)
        k = V.shape[1]
        VtV = tf.matmul(V_, V_, transpose_a=True)
        outer = tf.reshape(V_[:, :, None] * V_[:, None, :], (V.shape[0], k * k))
        M = tf.reshape(tf.matmul(D_, outer, transpose_a=True), (D.shape[1], k, k))
        A = VtV[None] + w_lhs * M + reg * tf.eye(k, dtype=tf.float64)[None]
        rhs = w_rhs * tf.matmul(D_, V_, transpose_a=True)
        return tf.linalg.solve(A, rhs[..., None])[..., 0].numpy()


def _weights(variant, alpha):
    if variant == "tie_wals":
        return 1.0, 1.0
    if variant == "wmf":
        return alpha, 1.0 + alpha
    raise ValueError(variant)


def fit_als(X, k=4, reg=1e-5, epochs=25, variant="tie_wals", alpha=None, c=0.001, seed=0, device=None):
    """Returns (U, V). For tie_wals, alpha = 1/c - 1 is computed as in TIE but unused.
    device. None = numpy on CPU, otherwise a TF device string (float64 on GPU)."""
    if alpha is None:
        alpha = 1.0 / c - 1.0
    rng = np.random.default_rng(seed)
    m, n = X.shape
    U = rng.normal(0.0, 1.0, size=(m, k))
    V = rng.normal(0.0, 1.0, size=(n, k))
    wl, wr = _weights(variant, alpha)
    upd = _als_update if device is None else (lambda *a: _als_update_tf(*a, device=device))
    for _ in range(epochs):
        U = upd(V, X.T, wl, wr, reg)
        V = upd(U, X, wl, wr, reg)
    return U, V


def foldin_als(V, obs, reg, variant="tie_wals", alpha=None, c=0.001, device=None):
    """Embeddings for unseen rows (TIE WalsRecommender.predict_new_entity, batched)."""
    if alpha is None:
        alpha = 1.0 / c - 1.0
    wl, wr = _weights(variant, alpha)
    if device is None:
        return _als_update(V, obs.T, wl, wr, reg)
    return _als_update_tf(V, obs.T, wl, wr, reg, device=device)


def predict(U, V, method="dot"):
    if method == "cosine":
        un = np.linalg.norm(U, axis=1, keepdims=True); un[un == 0] = 1
        vn = np.linalg.norm(V, axis=1, keepdims=True); vn[vn == 0] = 1
        U, V = U / un, V / vn
    return U @ V.T


# ---------------------------------------------------------------- BPR (TensorFlow)
def _tf():
    import tensorflow as tf
    return tf


def fit_bpr(X, k=16, lr=0.02, reg=0.01, epochs=100, batch=4096, seed=0,
            samples_per_epoch=None, device="/GPU:0", log_every=0):
    """Mini-batch version of TIE BPRRecommender.fit. Per-sample updates inside a batch
    are summed (scatter-add), matching sequential SGD when samples do not collide."""
    tf = _tf()
    m, n = X.shape
    if samples_per_epoch is None:
        samples_per_epoch = m * n
    steps = int(np.ceil(samples_per_epoch / batch))
    rng = np.random.default_rng(seed)
    nu = X.sum(1)
    pu = nu * (n - nu)
    pu = pu / pu.sum()
    with tf.device(device):
        tf.random.set_seed(seed)
        U = tf.Variable(rng.normal(0, 1, (m, k)).astype(np.float32))
        V = tf.Variable(rng.normal(0, 1, (n, k)).astype(np.float32))
        Xt = tf.constant(X.astype(np.float32))
        lu = tf.constant(np.log(np.maximum(pu, 1e-30)).astype(np.float32)[None, :])
        lr_t, reg_t = tf.constant(lr, tf.float32), tf.constant(reg, tf.float32)

        @tf.function(jit_compile=False)
        def run_epoch(nsteps):
            for _ in tf.range(nsteps):
                u = tf.random.categorical(lu, batch, dtype=tf.int32)[0]
                xu = tf.gather(Xt, u)
                i = tf.random.categorical(tf.math.log(xu), 1, dtype=tf.int32)[:, 0]
                j = tf.random.categorical(tf.math.log(1.0 - xu), 1, dtype=tf.int32)[:, 0]
                Uu, Vi, Vj = tf.gather(U, u), tf.gather(V, i), tf.gather(V, j)
                x = tf.reduce_sum(Uu * (Vi - Vj), axis=1, keepdims=True)
                s = tf.sigmoid(-x)
                dU = lr_t * (s * (Vi - Vj) - reg_t * Uu)
                dVi = lr_t * (s * Uu - reg_t * Vi)
                dVj = lr_t * (-s * Uu - reg_t * Vj)
                U.scatter_nd_add(u[:, None], dU)
                V.scatter_nd_add(i[:, None], dVi)
                V.scatter_nd_add(j[:, None], dVj)
            return tf.constant(0)

        for e in range(epochs):
            run_epoch(tf.constant(steps))
            if log_every and (e + 1) % log_every == 0:
                print(f"  bpr epoch {e + 1}/{epochs}", flush=True)
        return U.numpy().astype(np.float64), V.numpy().astype(np.float64)


def foldin_bpr(V, obs, lr=0.02, reg=0.01, epochs=100, k=None, seed=0, device="/GPU:0"):
    """TIE BPRRecommender.predict_new_entity for all rows at once. Each step every row
    draws one (positive, negative) pair. Steps = epochs * n (TIE). Rows are independent,
    so running them in parallel is exact up to the random draws."""
    tf = _tf()
    n, k = V.shape
    rng = np.random.default_rng(seed)
    with tf.device(device):
        tf.random.set_seed(seed + 1)
        E = tf.Variable(rng.normal(0, np.sqrt(1.0 / k), (len(obs), k)).astype(np.float32))
        Vt = tf.constant(V.astype(np.float32))
        lo = tf.constant(np.log(obs.astype(np.float32)))
        ln = tf.constant(np.log(1.0 - obs.astype(np.float32)))
        lr_t, reg_t = tf.constant(lr, tf.float32), tf.constant(reg, tf.float32)

        @tf.function
        def run(nsteps):
            for _ in tf.range(nsteps):
                i = tf.random.categorical(lo, 1, dtype=tf.int32)[:, 0]
                j = tf.random.categorical(ln, 1, dtype=tf.int32)[:, 0]
                d = tf.gather(Vt, i) - tf.gather(Vt, j)
                s = tf.sigmoid(-tf.reduce_sum(E * d, axis=1, keepdims=True))
                E.assign_add(lr_t * (s * d - reg_t * E))
            return tf.constant(0)

        run(tf.constant(int(epochs * n)))
        return E.numpy().astype(np.float64)
