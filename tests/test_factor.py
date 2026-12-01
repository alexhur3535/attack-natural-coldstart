"""Checks for the TIE ports. Reference loop copied from TIE wals_recommender._update_factor
(commit 9dae153, Apache License 2.0)."""
import numpy as np
from src.models import factor as F


def _tie_update_factor(opposing_factors, data, alpha, regularization_coefficient):
    p, k = opposing_factors.shape
    q = data.shape[1]

    def V_T_C_I_V(V, c_array):
        _, k = V.shape
        c_minus_i = c_array - 1
        nonzero_c = tuple(np.nonzero(c_minus_i)[0].tolist())
        product = np.zeros((k, k))
        for i in nonzero_c:
            v_i = np.expand_dims(V[i, :], axis=1)
            product += v_i @ v_i.T
        return product

    V = opposing_factors
    new_U = np.ndarray((q, k))
    V_T_V = V.T @ V
    for i in range(q):
        P_u = data[:, i]
        C_u = np.where(P_u > 0, alpha + 1, 1)
        inv = np.linalg.inv(V_T_V + V_T_C_I_V(V, C_u) + regularization_coefficient * np.identity(k))
        new_U[i, :] = inv @ V.T @ P_u
    return new_U


def test_tie_wals_port_matches_reference():
    rng = np.random.default_rng(0)
    D = (rng.random((40, 25)) < 0.2).astype(float)
    V = rng.normal(size=(40, 4))
    for c in (0.001, 0.3):
        ref = _tie_update_factor(V, D, 1 / c - 1, 1e-3)
        ours = F._als_update(V, D, *F._weights("tie_wals", 1 / c - 1), 1e-3)
        assert np.allclose(ref, ours, atol=1e-10)


def test_tie_wals_c_has_no_effect():
    rng = np.random.default_rng(1)
    D = (rng.random((40, 25)) < 0.2).astype(float)
    V = rng.normal(size=(40, 4))
    a = _tie_update_factor(V, D, 1 / 0.001 - 1, 1e-3)
    b = _tie_update_factor(V, D, 1 / 0.7 - 1, 1e-3)
    assert np.allclose(a, b)


def test_wmf_matches_closed_form():
    rng = np.random.default_rng(2)
    D = (rng.random((30, 10)) < 0.3).astype(float)
    V = rng.normal(size=(30, 3))
    alpha, reg = 5.0, 0.1
    ours = F._als_update(V, D, *F._weights("wmf", alpha), reg)
    for i in range(10):
        C = np.diag(1 + alpha * D[:, i])
        x = np.linalg.solve(V.T @ C @ V + reg * np.eye(3), V.T @ C @ D[:, i])
        assert np.allclose(ours[i], x)


def test_als_gpu_matches_cpu():
    rng = np.random.default_rng(3)
    D = (rng.random((60, 30)) < 0.2).astype(float)
    V = rng.normal(size=(60, 8))
    for variant, alpha in (("tie_wals", 999.0), ("wmf", 20.0)):
        w = F._weights(variant, alpha)
        assert np.allclose(F._als_update(V, D, *w, 1.0), F._als_update_tf(V, D, *w, 1.0), atol=1e-8)
