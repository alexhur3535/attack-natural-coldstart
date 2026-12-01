"""v2 neural baselines on GPU (S3). Added after the v2 test of the closed-form models, under their own freeze event
`freeze_v2b` (results/v2/freeze_v2b.json) and marked as a post hoc addition. Nothing here changes a frozen v2 run.

All four are written in TensorFlow 2.16 like src/models/neural.py (no second framework). The reference code was read
from the authors' repositories (cloned to ext/neural_refs/, never executed) and re-implemented here, no code was
copied (licences. FlowCF and AlphaRec repositories carry no licence file, PIAVAE is CC BY-NC 4.0). Deviations are
listed per model.

lightgcn     LightGCN (He et al., SIGIR 2020). v1 code and v1 grid unchanged (src/models/neural.py, fold-in of an
             unseen report without gradient steps).
flowcf       FlowCF (Liu, Zhang, Wang, Ying, Caverlee, KDD 2025, github.com/chengkai-liu/FlowCF @4ddc39a).
             Behaviour-guided Bernoulli source x0 ~ Bern(item frequency), discrete interpolation
             x_t = where(u <= t, x1, x0) on the grid t in {0, 1/T, ..., (T-1)/T}, MLP [n + 10] -> 300 -> 300 -> n
             (dropout 0.1 before every linear layer, tanh, sinusoidal time embedding with 2 pi frequencies and one
             linear layer, Xavier normal), MSE to x1, Adam 1e-3, batch 4096. Inference starts from the observed items
             at step T - s, takes s - 1 Euler steps with argmax and the observed items kept, returns the last x1
             prediction. Deviation. the authors stop on validation NDCG@10 with patience 10, here the epoch count is a
             grid value chosen on the validation fold like every other model.
multvae_pia  Mult-VAE + PIA (Vuong, Monteil, Dang, Vaskovych, Le, Nguyen, ICLR 2026, github.com/amazon-science/PIAVAE
             @f72d408). Learnable item anchors a_i (latent dim, N(0, 1) init). Per batch, B items are drawn uniformly
             from the items with a positive in the batch, and lambda * mean_{u,k} x_{u,i_k} ||z_u - a_{i_k}||^2 is
             added to the Mult-VAE loss (z_u the posterior sample, detached during the first 10 epochs, the ml-20m
             warm-up). The Mult-VAE part is the frozen v2 Mult-VAE (v1 architecture, its P1 overall choice of the same
             seed, P2 for P2), only lambda is searched. Deviations. Gaussian posterior with the analytic KL instead of
             the authors' IAF posterior (keeps the base identical to our Mult-VAE so the difference is PIA alone),
             fixed lambda instead of doubling it whenever validation NDCG@100 stalls for 5 epochs.
alpharec     AlphaRec-style (Sheng, Zhang, Zhang, Chen, Wang, Chua, ICLR 2025, github.com/LehengTHU/AlphaRec @4b6c6cf).
             Frozen item text embeddings (bge-m3 of the ATT&CK description, the same vectors as L3AE-style, in place of
             text-embedding-3-large), report embedding = mean of its items' text embeddings, a shared 2-layer MLP
             (1024 -> 1536 LeakyReLU -> 64), 2 LightGCN layers, cosine scores, InfoNCE with temperature tau and 256
             sampled negatives per positive, Adam 5e-4, batch 4096 pairs. Fold-in of an unseen report as LightGCN
             (layer 0 is the MLP of its mean text embedding). A technique never observed in the fit matrix keeps its
             text embedding and no graph term. Deviations. negatives are drawn from the techniques seen in the fit
             matrix only (the zero-shot reading of AlphaRec, a cold technique enters only through its text), epoch
             count is a grid value instead of early stopping with patience 20.
"""
from __future__ import annotations

import hashlib
import math

import numpy as np

from src.models import neural as N

NEW = ("lightgcn", "flowcf", "multvae_pia", "alpharec")
_CACHE = {}


def _tf():
    import tensorflow as tf
    return tf


def _xkey(X, seed, **hp):
    h = hashlib.sha1(np.ascontiguousarray(X, dtype=np.float32).tobytes()).hexdigest()[:16]
    return (h, seed) + tuple(sorted(hp.items()))


def _remember(key, value):
    """Keep the snapshots of the latest few trainings (one process walks one split at a time)."""
    if len(_CACHE) > 6:
        _CACHE.pop(next(iter(_CACHE)))
    _CACHE[key] = value
    return value


def _seeds(seed, k):
    return [int(seed) * 1000 + j for j in range(k)]


# ------------------------------------------------------------------ LightGCN with snapshots
def fit_lightgcn_snaps(X, epochs=(600, 1200), dim=64, layers=3, reg=1e-4, lr=1e-3, batch=2048, seed=0,
                       device="/GPU:0"):
    """src/models/neural.py fit_lightgcn line for line (same seeds, same batch order, same sampler), with the final
    embeddings also taken at the earlier grid epochs. The first 600 epochs of a 1200-epoch run are the 600-epoch run,
    so the v1 grid costs 1200 epochs per (layers, reg) instead of 1800. Returns {epoch: state}."""
    tf = _tf()
    m, n = X.shape
    rng = np.random.default_rng(seed)
    Rn, du, di = N._norm_adj(X)
    uu, ii = np.nonzero(X)
    nnz = len(uu)
    out = {}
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
                U, I, _ = N._propagate(tf, R, Eu, Ei, layers)
                pu, pi, pj = tf.gather(U, u), tf.gather(I, i), tf.gather(I, j)
                x = tf.reduce_sum(pu * (pi - pj), axis=1)
                loss = tf.reduce_mean(tf.nn.softplus(-x))
                e0 = tf.gather(Eu, u), tf.gather(Ei, i), tf.gather(Ei, j)
                loss += reg * tf.add_n([tf.reduce_sum(e ** 2) for e in e0]) / 2.0 / tf.cast(tf.shape(u)[0], tf.float32)
            g = tape.gradient(loss, [Eu, Ei])
            opt.apply_gradients(zip(g, [Eu, Ei]))
            return loss

        steps = int(np.ceil(nnz / batch))
        for ep in range(1, max(epochs) + 1):
            perm = rng.permutation(nnz)
            for b in range(steps):
                sel = perm[b * batch:(b + 1) * batch]
                step(tf.constant(uu[sel], tf.int32), tf.constant(ii[sel], tf.int32))
            if ep in epochs:
                U, I, its = N._propagate(tf, R, Eu, Ei, layers)
                out[ep] = {"U": U.numpy(), "I": I.numpy(), "its": [e.numpy() for e in its], "di": di, "layers": layers}
    return out


# ------------------------------------------------------------------ FlowCF
def _time_emb(t, dim):
    half = dim // 2
    freqs = np.exp(-math.log(10000.0) * np.arange(half, dtype=np.float32) / half) * 2 * math.pi
    a = np.asarray(t, dtype=np.float32)[:, None] * freqs[None]
    e = np.concatenate([np.cos(a), np.sin(a)], axis=1)
    if dim % 2:
        e = np.concatenate([e, np.zeros_like(e[:, :1])], axis=1)
    return e.astype(np.float32)


def fit_flowcf(X, n_steps=9, epochs=(100, 200, 500), dims=(300, 300), temb=10, drop=0.1, lr=1e-3, batch=4096,
               seed=0, device="/GPU:0"):
    """Returns {epoch: weights}. One training run, snapshots at the requested epochs."""
    tf = _tf()
    m, n = X.shape
    rng = np.random.default_rng(seed)
    freq = (X.sum(0) / m).astype(np.float32)
    sizes = [n + temb] + list(dims) + [n]
    ss = _seeds(seed, len(sizes) + 1)
    snaps = {}
    with tf.device(device):
        tf.random.set_seed(seed)
        W = {"te": tf.Variable(tf.keras.initializers.GlorotNormal(seed=ss[0])((temb, temb))),
             "tb": tf.Variable(tf.zeros(temb))}
        for k in range(len(sizes) - 1):
            W[f"w{k}"] = tf.Variable(tf.keras.initializers.GlorotNormal(seed=ss[k + 1])((sizes[k], sizes[k + 1])))
            W[f"b{k}"] = tf.Variable(tf.zeros(sizes[k + 1]))
        nl = len(sizes) - 1
        half = temb // 2
        fr = tf.constant(np.exp(-math.log(10000.0) * np.arange(half, dtype=np.float32) / half) * 2 * math.pi)
        Xt = tf.constant(X.astype(np.float32))
        fq = tf.constant(freq)
        opt = tf.keras.optimizers.Adam(lr)
        V = list(W.values())

        @tf.function
        def step(idx):
            x1 = tf.gather(Xt, idx)
            b = tf.shape(x1)[0]
            st = tf.random.uniform([b], 0, n_steps, dtype=tf.int32)
            t = tf.cast(st, tf.float32) / float(n_steps)
            x0 = tf.cast(tf.random.uniform(tf.shape(x1)) < fq[None, :], tf.float32)      # Bernoulli(freq)
            xt = tf.where(tf.random.uniform(tf.shape(x1)) <= t[:, None], x1, x0)
            a = t[:, None] * fr[None, :]
            e = tf.concat([tf.cos(a), tf.sin(a)], axis=1)
            with tf.GradientTape() as tape:
                h = tf.concat([xt, e @ W["te"] + W["tb"]], axis=1)
                for k in range(nl):
                    h = tf.nn.dropout(h, rate=drop) @ W[f"w{k}"] + W[f"b{k}"]
                    if k < nl - 1:
                        h = tf.tanh(h)
                loss = tf.reduce_mean(tf.reduce_mean((x1 - h) ** 2, axis=1))
            opt.apply_gradients(zip(tape.gradient(loss, V), V))
            return loss

        spe = int(np.ceil(m / batch))
        for ep in range(1, max(epochs) + 1):
            perm = rng.permutation(m)
            for b in range(spe):
                step(tf.constant(perm[b * batch:(b + 1) * batch], tf.int32))
            if ep in epochs:
                snaps[ep] = {k: v.numpy() for k, v in W.items()}
    return {"snaps": snaps, "n_steps": n_steps, "temb": temb, "nl": nl}


def _flow_net(Wt, x, t, temb, nl):
    e = _time_emb(np.full(len(x), t), temb)
    h = np.concatenate([x, e @ Wt["te"] + Wt["tb"]], axis=1)
    for k in range(nl):
        h = h @ Wt[f"w{k}"] + Wt[f"b{k}"]
        if k < nl - 1:
            h = np.tanh(h)
    return h


def score_flowcf(st, obs, s_steps):
    Wt, T = st["W"], st["n_steps"]
    ts = np.linspace(0, 1, T + 1)
    xb = np.asarray(obs, dtype=np.float32)
    xt = xb.copy()
    for i in range(T - s_steps, T):
        x1 = _flow_net(Wt, xt, ts[i], st["temb"], st["nl"])
        if i == T - 1:
            break
        pos = xt + (x1 - xt) / (1 - ts[i]) * (ts[i + 1] - ts[i])
        xt = np.logical_or(pos > 1 - pos, xb > 0).astype(np.float32)    # argmax over (1 - p, p), observed kept
    return x1


# ------------------------------------------------------------------ Mult-VAE + PIA
def fit_multvae_pia(X, latent, beta, epochs, lam, hidden=600, dropout=0.5, lr=1e-3, batch=500, warmup=10, seed=0,
                    device="/GPU:0"):
    """src/models/neural.py fit_multvae with the PIA anchor term. Same initialisation seed and batch order."""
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
        A = tf.Variable(tf.random.stateless_normal((n, latent), seed=[seed, 7]))
        V = list(W.values()) + [A]
        opt = tf.keras.optimizers.Adam(lr)
        Xt = tf.constant(X.astype(np.float32))
        spe = int(np.ceil(m / batch))
        total = spe * epochs

        @tf.function
        def step(idx, anneal, detach):
            x = tf.gather(Xt, idx)
            b = tf.shape(x)[0]
            cols = tf.where(tf.reduce_sum(x, 0) > 0)[:, 0]
            pick = tf.gather(cols, tf.random.uniform([b], 0, tf.shape(cols)[0], dtype=tf.int32))
            C = tf.gather(x, pick, axis=1)                       # C[u, k] = x[u, i_k]
            with tf.GradientTape() as tape:
                h = tf.math.l2_normalize(x, axis=1)
                h = tf.nn.dropout(h, rate=dropout)
                h = tf.tanh(h @ W["e1"] + W["b1"])
                o = h @ W["e2"] + W["b2"]
                mu, logvar = o[:, :latent], o[:, latent:]
                z = mu + tf.exp(0.5 * logvar) * tf.random.normal(tf.shape(mu))
                logits = tf.tanh(z @ W["d1"] + W["c1"]) @ W["d2"] + W["c2"]
                nll = -tf.reduce_mean(tf.reduce_sum(tf.nn.log_softmax(logits) * x, axis=1))
                kl = tf.reduce_mean(tf.reduce_sum(0.5 * (-logvar + tf.exp(logvar) + mu ** 2 - 1.0), axis=1))
                zz = tf.cond(detach, lambda: tf.stop_gradient(z), lambda: z)
                a = tf.gather(A, pick)
                D = tf.reduce_sum(zz ** 2, 1, keepdims=True) + tf.reduce_sum(a ** 2, 1)[None, :] - 2.0 * zz @ tf.transpose(a)
                loss = nll + anneal * kl + lam * tf.reduce_mean(D * C)
            opt.apply_gradients(zip(tape.gradient(loss, V), V))
            return loss

        t = 0
        for ep in range(epochs):
            perm = rng.permutation(m)
            for b in range(spe):
                step(tf.constant(perm[b * batch:(b + 1) * batch], tf.int32),
                     tf.constant(beta * min(1.0, t / total), tf.float32), tf.constant(ep < warmup))
                t += 1
        return {k: v.numpy() for k, v in W.items()}, latent


# ------------------------------------------------------------------ AlphaRec-style
def _mlp(W, T):
    h = T @ W["w1"] + W["b1"]
    h = np.where(h > 0, h, 0.01 * h)
    return h @ W["w2"] + W["b2"]


def fit_alpharec(X, T, tau, epochs=(25, 50, 100, 200), layers=2, dim=64, hidden=1536, n_neg=256, lr=5e-4,
                 batch=4096, seed=0, device="/GPU:0"):
    tf = _tf()
    m, n = X.shape
    d_in = T.shape[1]
    rng = np.random.default_rng(seed)
    du = X.sum(1)
    Tu = np.divide(X @ T, du[:, None], out=np.zeros((m, d_in)), where=du[:, None] > 0).astype(np.float32)
    Rn, _, di = N._norm_adj(X)
    warm = X.sum(0) > 0
    uu, ii = np.nonzero(X)
    snaps = {}
    with tf.device(device):
        tf.random.set_seed(seed)
        g = tf.random.Generator.from_seed(seed)
        b1, b2 = 1.0 / math.sqrt(d_in), 1.0 / math.sqrt(hidden)            # torch nn.Linear default init
        W = {"w1": tf.Variable(g.uniform((d_in, hidden), -b1, b1)), "b1": tf.Variable(g.uniform((hidden,), -b1, b1)),
             "w2": tf.Variable(g.uniform((hidden, dim), -b2, b2)), "b2": tf.Variable(g.uniform((dim,), -b2, b2))}
        V = list(W.values())
        R = tf.constant(Rn)
        TuT, TiT = tf.constant(Tu), tf.constant(T.astype(np.float32))
        Xt = tf.constant(X.astype(np.float32))
        negmask = tf.constant(warm.astype(np.float32))
        opt = tf.keras.optimizers.Adam(lr)

        def mlp(Z):
            return tf.nn.leaky_relu(Z @ W["w1"] + W["b1"], alpha=0.01) @ W["w2"] + W["b2"]

        def compute():
            u, i = mlp(TuT), mlp(TiT)
            us, its = [u], [i]
            for _ in range(layers):
                us.append(R @ its[-1])
                its.append(tf.transpose(R) @ us[-2])
            return tf.add_n(us) / (layers + 1), tf.add_n(its) / (layers + 1), its

        @tf.function
        def step(u, i):
            allow = negmask[None, :] * (1.0 - tf.gather(Xt, u))           # warm techniques the report lacks
            c = tf.cumsum(allow, axis=1)                                  # uniform draw with replacement among them
            k = tf.floor(tf.random.uniform([tf.shape(u)[0], n_neg]) * c[:, -1:]) + 1.0
            j = tf.searchsorted(c, k, side="left", out_type=tf.int32)
            with tf.GradientTape() as tape:
                U, I, _ = compute()
                pu = tf.math.l2_normalize(tf.gather(U, u), axis=1)
                In = tf.math.l2_normalize(I, axis=1)
                Sall = pu @ tf.transpose(In) / tau                      # cosine to every technique (627 columns)
                pos = tf.gather(Sall, i[:, None], batch_dims=1)[:, 0]
                neg = tf.gather(Sall, j, batch_dims=1)                  # same values as gathering the negatives
                loss = tf.reduce_mean(tf.reduce_logsumexp(tf.concat([pos[:, None], neg], 1), axis=1) - pos)
            opt.apply_gradients(zip(tape.gradient(loss, V), V))
            return loss

        nnz = len(uu)
        spe = int(np.ceil(nnz / batch))
        for ep in range(1, max(epochs) + 1):
            perm = rng.permutation(nnz)
            for b in range(spe):
                sel = perm[b * batch:(b + 1) * batch]
                step(tf.constant(uu[sel], tf.int32), tf.constant(ii[sel], tf.int32))
            if ep in epochs:
                _, I, its = compute()
                snaps[ep] = {"W": {k: v.numpy() for k, v in W.items()}, "I": I.numpy(),
                             "its": [e.numpy() for e in its]}
    return {"snaps": snaps, "di": di, "layers": layers, "T": T.astype(np.float32)}


def score_alpharec(st, obs):
    """Fold-in. Layer 0 is the MLP of the report's mean text embedding, layer l sums the training-graph item
    embeddings of layer l - 1 over the observed items with 1 / sqrt(d_u d_i), the final embedding is the mean of the
    layers, cosine against the final item embeddings."""
    s = st["snap"]
    T, di, K = st["T"], st["di"], st["layers"]
    du = obs.sum(1)
    Tu = np.divide(obs @ T, du[:, None], out=np.zeros((len(obs), T.shape[1]), dtype=np.float32),
                   where=du[:, None] > 0)
    su = np.where(du > 0, 1.0 / np.sqrt(np.maximum(du, 1)), 0.0)
    si = np.where(di > 0, 1.0 / np.sqrt(np.maximum(di, 1)), 0.0)
    Rn = obs * su[:, None] * si[None, :]
    acc = _mlp(s["W"], Tu)
    for l in range(K):
        acc = acc + Rn @ s["its"][l]
    U = acc / (K + 1)
    U = U / (np.linalg.norm(U, axis=1, keepdims=True) + 1e-12)
    I = s["I"] / (np.linalg.norm(s["I"], axis=1, keepdims=True) + 1e-12)
    return U @ I.T
