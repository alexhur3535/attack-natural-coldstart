"""Neural baselines B6 Mult-VAE and B7 LightGCN, written directly in TensorFlow 2.16
(the env already has TF on GPU, so no second framework is installed).

Mult-VAE (Liang, Krishnan, Hoffman, Jebara, WWW 2018)
  input L2-normalised and dropped out, encoder n -> hidden -> 2*latent (tanh),
  decoder latent -> hidden -> n, multinomial log-likelihood, KL weight annealed
  linearly from 0 to beta over the run, Adam. Scoring encodes the observed items of a
  report with the posterior mean (no dropout), so unseen reports need no fold-in.

LightGCN (He, Deng, Wang, Li, Zhang, Wang, SIGIR 2020)
  layer-0 embeddings for reports and techniques, K propagation layers on the
  symmetric normalised bipartite graph, final embedding = mean of layers 0..K,
  BPR loss with L2 on the layer-0 embeddings of the batch, Adam.
  Unseen reports (P1 to P4). the report is attached to the trained graph with its
  observed techniques, its layer-0 embedding is zero and technique embeddings are
  those of the training graph (the new report does not change them). Layer l of the
  new report is sum_i 1/sqrt(d_u d_i) * e_i^(l-1), so the final embedding is the mean
  of 0 and those K terms. This is fold-in without gradient steps.
"""
from __future__ import annotations

import numpy as np


def _tf():
    import tensorflow as tf
    return tf


# ---------------------------------------------------------------- Mult-VAE
def fit_multvae(X, hidden=600, latent=200, beta=0.2, dropout=0.5, epochs=200, lr=1e-3,
                batch=500, wd=0.0, seed=0, device="/GPU:0"):
    tf = _tf()
    m, n = X.shape
    rng = np.random.default_rng(seed)
    with tf.device(device):
        tf.random.set_seed(seed)
        init = tf.keras.initializers.GlorotUniform(seed=seed)
        W = {
            "e1": tf.Variable(init((n, hidden))), "b1": tf.Variable(tf.zeros(hidden)),
            "e2": tf.Variable(init((hidden, 2 * latent))), "b2": tf.Variable(tf.zeros(2 * latent)),
            "d1": tf.Variable(init((latent, hidden))), "c1": tf.Variable(tf.zeros(hidden)),
            "d2": tf.Variable(init((hidden, n))), "c2": tf.Variable(tf.zeros(n)),
        }
        opt = tf.keras.optimizers.Adam(lr)
        Xt = tf.constant(X.astype(np.float32))
        steps_per_epoch = int(np.ceil(m / batch))
        total = steps_per_epoch * epochs

        @tf.function
        def step(idx, anneal):
            x = tf.gather(Xt, idx)
            with tf.GradientTape() as tape:
                h = tf.math.l2_normalize(x, axis=1)
                h = tf.nn.dropout(h, rate=dropout)
                h = tf.tanh(h @ W["e1"] + W["b1"])
                o = h @ W["e2"] + W["b2"]
                mu, logvar = o[:, :latent], o[:, latent:]
                z = mu + tf.exp(0.5 * logvar) * tf.random.normal(tf.shape(mu))
                logits = tf.tanh(z @ W["d1"] + W["c1"]) @ W["d2"] + W["c2"]
                nll = -tf.reduce_mean(tf.reduce_sum(tf.nn.log_softmax(logits) * x, axis=1))
                kl = tf.reduce_mean(tf.reduce_sum(
                    0.5 * (-logvar + tf.exp(logvar) + mu ** 2 - 1.0), axis=1))
                loss = nll + anneal * kl
                if wd:
                    loss += wd * tf.add_n([tf.nn.l2_loss(W[k]) for k in ("e1", "e2", "d1", "d2")])
            g = tape.gradient(loss, list(W.values()))
            opt.apply_gradients(zip(g, list(W.values())))
            return loss

        t = 0
        for _ in range(epochs):
            perm = rng.permutation(m)
            for b in range(steps_per_epoch):
                idx = perm[b * batch:(b + 1) * batch]
                step(tf.constant(idx, tf.int32), tf.constant(beta * min(1.0, t / total), tf.float32))
                t += 1
        return {k: v.numpy() for k, v in W.items()}, latent


def score_multvae(state, obs):
    W, latent = state
    x = obs / (np.linalg.norm(obs, axis=1, keepdims=True) + 1e-12)
    h = np.tanh(x @ W["e1"] + W["b1"])
    mu = (h @ W["e2"] + W["b2"])[:, :latent]
    return np.tanh(mu @ W["d1"] + W["c1"]) @ W["d2"] + W["c2"]


# ---------------------------------------------------------------- LightGCN
def _norm_adj(X):
    """Blocks of D^-1/2 A D^-1/2 for the bipartite graph. Returns (R_norm, du, di)
    with R_norm[u, i] = X[u, i] / sqrt(du * di)."""
    du, di = X.sum(1), X.sum(0)
    su = np.where(du > 0, 1.0 / np.sqrt(np.maximum(du, 1)), 0.0)
    si = np.where(di > 0, 1.0 / np.sqrt(np.maximum(di, 1)), 0.0)
    return (X * su[:, None] * si[None, :]).astype(np.float32), du, di


def _propagate(tf, R, Eu, Ei, layers):
    us, its = [Eu], [Ei]
    for _ in range(layers):
        u_next = R @ its[-1]
        i_next = tf.transpose(R) @ us[-1]
        us.append(u_next)
        its.append(i_next)
    return tf.add_n(us) / (layers + 1), tf.add_n(its) / (layers + 1), its


def fit_lightgcn(X, dim=64, layers=3, reg=1e-4, lr=1e-3, epochs=300, batch=2048, seed=0,
                 device="/GPU:0"):
    """One epoch = as many BPR triples as training interactions (users drawn by
    interaction, negatives uniform over unobserved techniques)."""
    tf = _tf()
    m, n = X.shape
    rng = np.random.default_rng(seed)
    Rn, du, di = _norm_adj(X)
    uu, ii = np.nonzero(X)
    nnz = len(uu)
    with tf.device(device):
        tf.random.set_seed(seed)
        init = tf.keras.initializers.RandomNormal(stddev=0.1, seed=seed)
        Eu, Ei = tf.Variable(init((m, dim))), tf.Variable(init((n, dim)))
        R = tf.constant(Rn)
        Xt = tf.constant(X.astype(np.float32))
        opt = tf.keras.optimizers.Adam(lr)

        @tf.function
        def step(u, i):
            j = tf.random.categorical(tf.math.log(1.0 - tf.gather(Xt, u)), 1, dtype=tf.int32)[:, 0]
            with tf.GradientTape() as tape:
                U, I, _ = _propagate(tf, R, Eu, Ei, layers)
                pu, pi, pj = tf.gather(U, u), tf.gather(I, i), tf.gather(I, j)
                x = tf.reduce_sum(pu * (pi - pj), axis=1)
                loss = tf.reduce_mean(tf.nn.softplus(-x))
                e0 = tf.gather(Eu, u), tf.gather(Ei, i), tf.gather(Ei, j)
                loss += reg * tf.add_n([tf.reduce_sum(e ** 2) for e in e0]) / 2.0 / tf.cast(tf.shape(u)[0], tf.float32)
            g = tape.gradient(loss, [Eu, Ei])
            opt.apply_gradients(zip(g, [Eu, Ei]))
            return loss

        steps = int(np.ceil(nnz / batch))
        for _ in range(epochs):
            perm = rng.permutation(nnz)
            for b in range(steps):
                sel = perm[b * batch:(b + 1) * batch]
                step(tf.constant(uu[sel], tf.int32), tf.constant(ii[sel], tf.int32))
        U, I, its = _propagate(tf, R, Eu, Ei, layers)
        return {"U": U.numpy(), "I": I.numpy(), "its": [e.numpy() for e in its],
                "di": di, "layers": layers}


def foldin_lightgcn(state, obs):
    """Final embeddings of unseen reports (see module docstring)."""
    du = obs.sum(1)
    di = state["di"]
    su = np.where(du > 0, 1.0 / np.sqrt(np.maximum(du, 1)), 0.0)
    si = np.where(di > 0, 1.0 / np.sqrt(np.maximum(di, 1)), 0.0)
    Rn = obs * su[:, None] * si[None, :]
    acc = np.zeros((len(obs), state["its"][0].shape[1]))
    for l in range(state["layers"]):
        acc += Rn @ state["its"][l]
    return acc / (state["layers"] + 1)
