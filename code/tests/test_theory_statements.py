"""Machine checks of the further statements of the theory: the two budgets, the innovation form
of a block deletion under a general covariance (Proposition 6), the conditional and frequentist
variance (Proposition 7), the mean-square accounting of a deletion (Proposition 8), the behaviour
in the smoothing parameter (Proposition 10), the closed-form example of a non-monotone
information-loss factor and the selection term of a data-driven smoothing parameter.  Every
identity is rebuilt from its statement with numpy.linalg only.
"""
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.linalg import inv, matrix_rank, solve
from numpy.testing import assert_allclose
from scipy.linalg import null_space
from scipy.special import erfc

from curvedowndate import simulation as sim
from curvedowndate.deletion import band_rows, diagnose, shift_decomposition
from curvedowndate.spectral import loocv_lambda_fast

SEEDS = range(5)


def coupon_design(rng, m, n):
    """Rows that mimic coupon streams on an equidistant grid."""
    A = np.zeros((m, n))
    for i in range(m):
        k = int(rng.integers(1, 5))
        s = int(rng.integers(0, n - k + 1))
        A[i, s:s + k] = rng.uniform(0, 5)
        A[i, s + k - 1] += 100.0
    return A


def low_rank_design(rng, m, r, n):
    """An m x n matrix of rank r whose nonzero singular values are all one."""
    X = np.linalg.qr(rng.normal(size=(m, r)))[0]
    Y = np.linalg.qr(rng.normal(size=(n, r)))[0].T
    return X @ Y


def penalty(n):
    R = np.diff(np.eye(n), 2, axis=0)
    return R.T @ R


def split(A, B):
    """(Rows of the block, retained rows, indices of the retained rows)."""
    O = np.setdiff1d(np.arange(A.shape[0]), B)
    return A[B], A[O], O


def smooth_truth(n):
    """A discount curve with a hump: smooth, but not affine on the grid."""
    k = np.arange(1, n + 1)
    return np.exp(-0.015 * k) - 0.02 * np.exp(-((k - 0.5 * n) / 2.0) ** 2)


def homoscedastic(seed, m=36, n=10, b=3, sigma=0.3):
    """A Tikhonov problem z = A d* + eps, Cov eps = sigma^2 I, with a deleted block."""
    rng = np.random.default_rng(seed)
    A = coupon_design(rng, m, n)
    L = penalty(n)
    B = np.sort(rng.choice(m, b, replace=False))
    d_star = smooth_truth(n)
    lam = float(np.exp(rng.uniform(np.log(0.5), np.log(500))))
    U, A_O, O = split(A, B)
    G, Gm = A.T @ A, A_O.T @ A_O
    H, Hm = G + lam * L, Gm + lam * L
    Hinv, Hminv = inv(H), inv(Hm)
    return SimpleNamespace(
        rng=rng, A=A, L=L, B=B, O=O, U=U, A_O=A_O, d_star=d_star, lam=lam, sigma=sigma,
        m=m, n=n, b=len(B), G=G, Gm=Gm, H=H, Hm=Hm, Hinv=Hinv, Hminv=Hminv, C=Hminv - Hinv,
        M=np.eye(len(B)) - U @ Hinv @ U.T, W=np.eye(m)[B] - U @ Hinv @ A.T,
    )


# ---- the two budgets -------------------------------------------------------------------------------

@pytest.mark.parametrize("seed", SEEDS)
def test_noise_budget_is_b_minus_the_degrees_of_freedom_given_back(seed):
    p = homoscedastic(seed)
    edf, edfm = np.trace(p.Hinv @ p.G), np.trace(p.Hminv @ p.Gm)
    assert_allclose(np.trace(solve(p.M, p.W @ p.W.T)), p.b - (edf - edfm), rtol=1e-9, atol=1e-10)
    assert_allclose(edf - edfm, p.lam * np.trace(p.L @ p.C), rtol=1e-9, atol=1e-12)
    assert 0 <= edf - edfm <= p.b


@pytest.mark.parametrize("seed", SEEDS)
def test_two_budgets_and_the_certificate_for_both_parts(seed):
    p = homoscedastic(seed)
    edf, edfm = np.trace(p.Hinv @ p.G), np.trace(p.Hminv @ p.Gm)
    u = p.L @ p.d_star
    r_bias = p.lam * p.U @ p.Hinv @ u                        # E r_B
    assert_allclose(p.W @ p.A @ p.d_star, r_bias, rtol=1e-8, atol=1e-14)
    assert_allclose(r_bias @ solve(p.M, r_bias), p.lam ** 2 * u @ p.C @ u, rtol=1e-9)
    q = p.rng.normal(size=p.n)
    v, vm = q @ p.Hinv @ q, q @ p.Hminv @ q
    F2 = vm / v
    a = p.U @ p.Hinv @ q
    assert abs(-a @ solve(p.M, r_bias)) <= np.sqrt(v * (F2 - 1)) * np.sqrt(r_bias @ solve(p.M, r_bias)) * (1 + 1e-10)
    noise_map = -p.Hminv @ p.U.T @ p.W                       # noise part of the shift = noise_map @ eps
    variance = p.sigma ** 2 * q @ noise_map @ noise_map.T @ q
    assert variance <= v * (F2 - 1) * p.sigma ** 2 * (p.b - (edf - edfm)) * (1 + 1e-10)


@pytest.mark.parametrize("seed", SEEDS)
def test_leave_block_out_residuals_agree_with_izzo_et_al(seed):
    """Izzo, Smart, Chaudhuri and Zou (2021), eq. (19): the leave-k-out residuals solve
    (1 - h_ii) r_i = e_i + sum_{j != i} h_ij r_j, that is r = M^{-1} e with e the block of
    the full-sample residuals.  (Their Algorithm 2 prints h_ij / (1 - h_jj); with the roles
    of i and j exchanged the operator does not reproduce the leave-k-out residuals.)"""
    p = homoscedastic(seed)
    K = p.U @ p.Hinv @ p.U.T                      # the block of the hat matrix
    diag = np.diag(K)
    T = K / (1.0 - diag)[:, None]                 # T_ij = h_ij / (1 - h_ii), i != j
    np.fill_diagonal(T, 0.0)
    izzo = solve(np.eye(p.b) - T, np.diag(1.0 / (1.0 - diag)))
    assert_allclose(izzo, inv(p.M), rtol=1e-9)
    eps = p.sigma * p.rng.normal(size=p.m)
    z = p.A @ p.d_star + eps
    e = z - p.A @ (p.Hinv @ (p.A.T @ z))
    d_minus = p.Hminv @ (p.A_O.T @ z[p.O])
    assert_allclose(z[p.B] - p.U @ d_minus, izzo @ e[p.B], rtol=1e-10)
    printed = K / (1.0 - diag)[None, :]
    np.fill_diagonal(printed, 0.0)
    wrong = solve(np.eye(p.b) - printed, np.diag(1.0 / (1.0 - diag))) @ e[p.B]
    assert np.linalg.norm(wrong - z[p.B] + p.U @ d_minus) > 1e-6 * np.linalg.norm(e[p.B])


# ---- general covariance (innovation form) ----------------------------------------------------------

def general_covariance(seed, m=24, n=8, b=3):
    """The weighted problem of Proposition 6 with a full covariance."""
    rng = np.random.default_rng(seed)
    A = coupon_design(rng, m, n)
    L = penalty(n)
    B = np.sort(rng.choice(m, b, replace=False))
    O = np.setdiff1d(np.arange(m), B)
    V = rng.normal(size=(m, m))
    Sigma = V @ V.T + 0.5 * np.eye(m)
    Sinv = inv(Sigma)
    S_BB, S_BO, S_OB, S_OO = Sigma[np.ix_(B, B)], Sigma[np.ix_(B, O)], Sigma[np.ix_(O, B)], Sigma[np.ix_(O, O)]
    T = S_BO @ inv(S_OO)
    S_B = S_BB - S_BO @ inv(S_OO) @ S_OB
    U, A_O = A[B], A[O]
    Ut = U - T @ A_O
    d_star = smooth_truth(n)
    lam = float(np.exp(rng.uniform(np.log(0.5), np.log(500))))
    eps = rng.normal(size=m)
    z = A @ d_star + eps
    z_B, z_O = z[B], z[O]
    nu = z_B - T @ z_O
    H = A.T @ Sinv @ A + lam * L
    Hm = A_O.T @ inv(S_OO) @ A_O + lam * L
    Hinv, Hminv = inv(H), inv(Hm)
    d, dm = Hinv @ (A.T @ Sinv @ z), Hminv @ (A_O.T @ inv(S_OO) @ z_O)
    return SimpleNamespace(
        rng=rng, A=A, L=L, B=B, O=O, U=U, A_O=A_O, Sigma=Sigma, Sinv=Sinv, S_OO=S_OO, S_B=S_B, T=T,
        Ut=Ut, d_star=d_star, lam=lam, eps=eps, z=z, z_B=z_B, z_O=z_O, nu=nu, H=H, Hm=Hm,
        Hinv=Hinv, Hminv=Hminv, d=d, dm=dm, rho=nu - Ut @ d, Mc=S_B - Ut @ Hinv @ Ut.T,
        m=m, n=n, b=len(B),
    )


def symmetric_root(S):
    """S^{1/2} of a symmetric positive definite matrix."""
    w, Q = np.linalg.eigh(S)
    return (Q * np.sqrt(np.maximum(w, 0.0))) @ Q.T


@pytest.mark.parametrize("seed", SEEDS)
def test_innovation_form_of_block_deletion(seed):
    p = general_covariance(seed)
    S_Binv = inv(p.S_B)
    # (a) the information of the block enters through the innovation only
    assert_allclose(p.A.T @ p.Sinv @ p.A, p.A_O.T @ inv(p.S_OO) @ p.A_O + p.Ut.T @ S_Binv @ p.Ut, rtol=1e-9)
    assert_allclose(p.Hm, p.H - p.Ut.T @ S_Binv @ p.Ut, rtol=1e-10)
    assert_allclose(p.A.T @ p.Sinv @ p.z, p.A_O.T @ inv(p.S_OO) @ p.z_O + p.Ut.T @ S_Binv @ p.nu, rtol=1e-9)
    # (b) downdate identities
    S_Bh = inv(symmetric_root(p.S_B))
    eta = np.linalg.eigvalsh(S_Bh @ p.Ut @ p.Hinv @ p.Ut.T @ S_Bh.T).max()
    assert eta < 1 and np.linalg.eigvalsh(p.Mc).min() > 0
    assert_allclose(p.Hminv - p.Hinv, p.Hinv @ p.Ut.T @ solve(p.Mc, p.Ut @ p.Hinv), rtol=1e-9)
    assert_allclose(p.Hminv @ p.Ut.T @ S_Binv, p.Hinv @ p.Ut.T @ inv(p.Mc), rtol=1e-9)
    delta = p.dm - p.d
    assert_allclose(delta, -p.Hminv @ p.Ut.T @ S_Binv @ p.rho, rtol=1e-9)
    assert_allclose(p.nu - p.Ut @ p.dm, p.S_B @ solve(p.Mc, p.rho), rtol=1e-9)
    q = p.rng.normal(size=p.n)
    at = p.Ut @ p.Hinv @ q
    assert q @ delta == pytest.approx(-(at @ solve(p.Mc, p.rho)), rel=1e-9)
    C = p.Hminv - p.Hinv
    assert abs(q @ delta) <= np.sqrt(q @ C @ q) * np.sqrt(p.rho @ solve(p.Mc, p.rho)) * (1 + 1e-10)
    # attainment: the functional with Utilde H^{-1} q* = rho_B saturates the bound
    q_star = p.H @ p.Ut.T @ solve(p.Ut @ p.Ut.T, p.rho)
    assert_allclose(p.Ut @ p.Hinv @ q_star, p.rho, rtol=1e-8)
    assert abs(q_star @ delta) == pytest.approx(p.rho @ solve(p.Mc, p.rho), rel=1e-8)
    # substituting rho_B for r_B while keeping U and M is wrong
    M_naive = np.eye(p.b) - p.U @ p.Hinv @ p.U.T
    naive = -((p.U @ p.Hinv @ q) @ solve(M_naive, p.z_B - p.U @ p.d))
    assert not np.isclose(naive, q @ delta, rtol=1e-3, atol=1e-12)
    # (c) bias and noise parts
    bias = p.lam * p.Ut @ p.Hinv @ (p.L @ p.d_star)
    zeta = p.eps[p.B] - p.T @ p.eps[p.O]
    bracket = zeta - p.Ut @ p.Hinv @ (p.A_O.T @ inv(p.S_OO) @ p.eps[p.O] + p.Ut.T @ S_Binv @ zeta)
    assert_allclose(p.rho, bias + bracket, rtol=1e-8, atol=1e-12)
    noise_map = np.eye(p.m)[p.B] - p.T @ np.eye(p.m)[p.O] - p.Ut @ p.Hinv @ (p.A.T @ p.Sinv)
    assert_allclose(noise_map @ p.eps, bracket, rtol=1e-8, atol=1e-12)
    assert_allclose(noise_map @ p.Sigma @ noise_map.T,
                    p.Mc - p.lam * p.Ut @ p.Hinv @ p.L @ p.Hinv @ p.Ut.T, rtol=1e-8, atol=1e-10)
    # (d) whitened form
    A_w, U_w = inv(symmetric_root(p.S_OO)) @ p.A_O, S_Bh @ p.Ut
    assert_allclose(p.H, A_w.T @ A_w + U_w.T @ U_w + p.lam * p.L, rtol=1e-9)
    assert_allclose(p.Hm, A_w.T @ A_w + p.lam * p.L, rtol=1e-9)
    # a single deleted row: the bound is always attained
    single = general_covariance(seed, b=1)
    rho1 = single.nu - single.Ut @ single.d
    for q1 in (single.rng.normal(size=single.n), np.ones(single.n)):
        shift1 = q1 @ (single.dm - single.d)
        bound1 = np.sqrt((q1 @ (single.Hminv - single.Hinv) @ q1) * (rho1 @ solve(single.Mc, rho1)))
        assert abs(shift1) == pytest.approx(bound1, rel=1e-9)


# ---- variance of the estimator and of the shift ------------------------------------------------------

@pytest.mark.parametrize("seed", SEEDS)
def test_conditional_and_frequentist_variance(seed):
    p = homoscedastic(seed)
    q = p.rng.normal(size=p.n)
    v = q @ p.Hinv @ q
    noise_cov = p.Hminv @ p.U.T @ p.W @ p.W.T @ p.U @ p.Hminv        # Cov(shift) / sigma^2
    var_shift = q @ noise_cov @ q
    budget = q @ p.C @ q
    assert_allclose(var_shift, budget - p.lam * (q @ p.C @ p.L @ p.C @ q), rtol=1e-9, atol=1e-12 * budget)
    assert 0 <= var_shift < budget
    var_est = q @ p.Hinv @ p.G @ p.Hinv @ q
    assert_allclose(var_est, v - p.lam * (q @ p.Hinv @ p.L @ p.Hinv @ q), rtol=1e-9, atol=1e-14)
    assert var_est < v
    Lhalf = symmetric_root(p.L)
    # the term subtracted is the squared norm of L^{1/2} H^{-1} q
    assert_allclose(q @ p.Hinv @ p.L @ p.Hinv @ q, np.linalg.norm(Lhalf @ p.Hinv @ q) ** 2, rtol=1e-9, atol=1e-14)
    # a generic functional: C q is not affine on the grid and the bound is strict
    assert np.linalg.norm(Lhalf @ p.C @ q) > 0.5 * np.linalg.norm(p.C @ q)
    assert p.lam * (q @ p.C @ p.L @ p.C @ q) > 1e-6 * budget
    # the variance of the noise part in simulated shifts
    noise = p.rng.normal(size=(20000, p.m))
    weights = p.W.T @ (p.U @ (p.Hminv @ q))                           # (W_B' U H_-^{-1} q)_i
    sample = p.sigma * (noise @ weights)
    assert np.var(sample) == pytest.approx(p.sigma ** 2 * var_shift, rel=0.04)
    # a functional without weights on the deleted rows: shift, variance and budget all vanish
    q0 = null_space(p.U @ p.Hinv) @ p.rng.normal(size=p.n - p.b)
    assert np.linalg.norm(p.C @ q0) < 1e-9 * np.linalg.norm(p.C)
    assert abs(q0 @ noise_cov @ q0) < 1e-12 * budget


@pytest.mark.parametrize("seed", SEEDS)
def test_frequentist_variance_of_the_truncated_estimate(seed):
    """The line for d_- in Proposition 7: Var(q'd_-) = sigma^2 [v_-(q) - lambda ||L^{1/2} H_-^{-1} q||^2],
    which is not larger than the conditional variance sigma^2 v_-(q)."""
    p = homoscedastic(seed)
    q = p.rng.normal(size=p.n)
    v_minus = q @ p.Hminv @ q
    var_truncated = q @ p.Hminv @ (p.A_O.T @ p.A_O) @ p.Hminv @ q            # Var(q'd_-) / sigma^2
    assert_allclose(var_truncated, v_minus - p.lam * (q @ p.Hminv @ p.L @ p.Hminv @ q), rtol=1e-9, atol=1e-14)
    assert 0 <= var_truncated < v_minus
    # the term subtracted is the squared norm of L^{1/2} H_-^{-1} q
    Lhalf = symmetric_root(p.L)
    assert_allclose(q @ p.Hminv @ p.L @ p.Hminv @ q, np.linalg.norm(Lhalf @ p.Hminv @ q) ** 2, rtol=1e-9, atol=1e-14)
    # the same variance in simulated estimates d_- = H_-^{-1} A_O' z_O with z_O = A_O d* + sigma eps
    noise = p.rng.normal(size=(20000, p.m - p.b))
    sample = p.sigma * (noise @ (p.A_O @ (p.Hminv @ q)))
    assert np.var(sample) == pytest.approx(p.sigma ** 2 * var_truncated, rel=0.04)


def test_variance_bound_is_attained_when_the_downdate_is_affine():
    """Here C = (1/4) ones(3, 3) for every lambda: every functional attains the bound of
    Proposition 7 although C is not zero."""
    A = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 1.0, 1.0]])
    L, B = penalty(3), np.array([3])
    U, A_O, _ = split(A, B)
    for lam in (0.3, 2.0):
        Hinv, Hminv = inv(A.T @ A + lam * L), inv(A_O.T @ A_O + lam * L)
        C = Hminv - Hinv
        assert_allclose(C, 0.25 * np.ones((3, 3)), rtol=1e-10, atol=1e-12)
        W = np.eye(4)[B] - U @ Hinv @ A.T
        noise_cov = Hminv @ U.T @ W @ W.T @ U @ Hminv
        assert_allclose(noise_cov, C, rtol=1e-9, atol=1e-12)
        # the truncated estimate attains its own bound, sigma^2 v_-(q), on a functional that the
        # reduced fit sends to the null space of the penalty: q = H_-^{-1} 1 and L 1 = 0
        q = solve(Hminv, np.ones(3))
        assert_allclose(q @ Hminv @ (A_O.T @ A_O) @ Hminv @ q, q @ Hminv @ q, rtol=1e-9, atol=1e-12)
    # dependent columns of L^{1/2} H^{-1} U' (n = 3, rank L = 1, b = 3): the two forms of the
    # equality condition are one and the same vector, L^{1/2} C q
    rng = np.random.default_rng(5)
    L2, Lhalf = penalty(3), symmetric_root(penalty(3))
    for _ in range(5):
        A2 = rng.normal(size=(8, 3)) * 3 + 8
        B2 = np.sort(rng.choice(8, 3, replace=False))
        U2, A_O2, _ = split(A2, B2)
        lam = float(np.exp(rng.uniform(np.log(0.2), np.log(50))))
        Hinv, Hminv = inv(A2.T @ A2 + lam * L2), inv(A_O2.T @ A_O2 + lam * L2)
        X = Lhalf @ Hinv @ U2.T
        singular = np.linalg.svd(X, compute_uv=False)
        assert singular[0] > 1e-3 and singular[1] < 1e-6 * singular[0]
        # a functional with U H_-^{-1} q in the null space of X: the bound is attained
        q2 = solve(U2 @ Hminv, null_space(X)[:, 0])
        inner = U2 @ Hminv @ q2
        assert np.linalg.norm(X @ inner) < 1e-12 * np.linalg.norm(X) * np.linalg.norm(inner)
        W2 = np.eye(8)[B2] - U2 @ Hinv @ A2.T
        variance = q2 @ Hminv @ U2.T @ W2 @ W2.T @ U2 @ Hminv @ q2
        budget = q2 @ (Hminv - Hinv) @ q2
        assert budget > 1e-12 and abs(variance - budget) < 1e-9 * budget
        # and for every functional the two forms coincide
        q3 = rng.normal(size=3)
        assert_allclose(Lhalf @ (Hminv - Hinv) @ q3, X @ (U2 @ Hminv @ q3), rtol=1e-8, atol=1e-14)


# ---- mean-square accounting of the deletion ---------------------------------------------------------

def accounting(p, q):
    """Bias, variance and cross terms of Proposition 8 for the homoscedastic problem p."""
    sigma2 = p.sigma ** 2
    u = p.L @ p.d_star
    bias_T, bias_Tm = -p.lam * (q @ p.Hinv @ u), -p.lam * (q @ p.Hminv @ u)
    var_T = sigma2 * q @ p.Hinv @ p.G @ p.Hinv @ q
    var_Tm = sigma2 * q @ p.Hminv @ p.Gm @ p.Hminv @ q
    return (bias_Tm ** 2 - bias_T ** 2,
            sigma2 * (q @ p.C @ q - p.lam * q @ p.C @ p.L @ p.C @ q),
            -2 * p.lam * sigma2 * (q @ p.C @ p.L @ p.Hinv @ q), var_T, var_Tm)


@pytest.mark.parametrize("seed", SEEDS)
def test_mean_square_accounting(seed):
    p = homoscedastic(seed)
    q = p.rng.normal(size=p.n)
    sigma2 = p.sigma ** 2
    Bq, Vq, Xq, var_T, var_Tm = accounting(p, q)
    a = p.U @ p.Hinv @ q
    w_O = p.A_O @ p.Hinv @ q
    G_OB = p.A_O @ p.Hinv @ p.U.T
    unit = sigma2 * (q @ p.C @ q)
    assert_allclose(Xq, 2 * sigma2 * (w_O @ G_OB @ solve(p.M, a) - a @ a), rtol=1e-6, atol=1e-9 * unit)
    assert_allclose(var_Tm - var_T, Vq + Xq, rtol=1e-6, atol=1e-9 * unit)
    assert 0 <= Vq <= sigma2 * q @ p.C @ q
    assert 0 <= var_Tm <= sigma2 * q @ p.Hminv @ q
    # the change of the mean-square error in simulated samples
    noise = p.rng.normal(size=(40000, p.m))
    T = p.sigma * (noise @ (p.A @ (p.Hinv @ q))) + q @ p.Hinv @ p.G @ p.d_star
    Tm = p.sigma * (noise[:, p.O] @ (p.A_O @ (p.Hminv @ q))) + q @ p.Hminv @ p.Gm @ p.d_star
    tau = q @ p.d_star
    mse_gain = np.mean((Tm - tau) ** 2) - np.mean((T - tau) ** 2)
    assert abs(mse_gain - (Bq + Vq + Xq)) < 0.05 * sigma2 * (q @ p.Hminv @ q)


def test_mean_square_counterexamples():
    # the scalar example: n = 1, m = 2, A = (1, 1)', L = 1, lambda = 4, B = {1}
    G1, G1m, L1 = np.array([[2.0]]), np.array([[1.0]]), np.array([[1.0]])
    h1, h1m = inv(G1 + 4 * L1), inv(G1m + 4 * L1)
    assert (h1 @ G1 @ h1)[0, 0] == pytest.approx(1 / 18, rel=1e-12)
    assert (h1m @ G1m @ h1m)[0, 0] == pytest.approx(1 / 25, rel=1e-12)
    # the scalar criterion: the variance decreases exactly when g g_- < (lambda l)^2
    for g, gm, ll in ((2.0, 1.0, 4.0), (5.0, 0.3, 1.5), (2.0, 1.0, 1.0), (5.0, 2.5, 1.2)):
        assert (gm / (gm + ll) ** 2 < g / (g + ll) ** 2) == (g * gm < ll ** 2)
    # the bound Var T_- - Var T <= sigma^2 (v_- - v) fails: n = 2, B = {3}, q = e1
    A = np.array([[1.0, 0.0], [1.0, -1.0], [0.0, 1.0]])
    L = np.array([[1.0, -1.0], [-1.0, 1.0]])
    B, q = np.array([2]), np.array([1.0, 0.0])
    U, A_O, _ = split(A, B)
    for lam in (0.5, 2.0, 7.0):
        H, Hm = A.T @ A + lam * L, A_O.T @ A_O + lam * L
        v, vm = q @ inv(H) @ q, q @ inv(Hm) @ q
        var_T = q @ inv(H) @ (A.T @ A) @ inv(H) @ q
        var_Tm = q @ inv(Hm) @ (A_O.T @ A_O) @ inv(Hm) @ q
        assert v == pytest.approx((2 + lam) / (2 * lam + 3), rel=1e-12)
        assert vm == pytest.approx(1.0, rel=1e-12)
        assert var_T == pytest.approx(2 * (lam ** 2 + 3 * lam + 3) / (2 * lam + 3) ** 2, rel=1e-12)
        assert var_Tm == pytest.approx(1.0, rel=1e-12)
        assert var_Tm - var_T - (vm - v) == pytest.approx(lam / (2 * lam + 3) ** 2, rel=1e-10)


# ---- behaviour in the smoothing parameter ------------------------------------------------------------

LAMBDAS = (1.0, 1e2, 1e4, 1e6, 1e8)


def F2_of(A, L, B, lam, q):
    """Squared information-loss factor of the functional q at the smoothing parameter lam."""
    _, A_O, _ = split(A, B)
    return (q @ inv(A_O.T @ A_O + lam * L) @ q) / (q @ inv(A.T @ A + lam * L) @ q)


def eta_of(A, L, B, lam):
    """Largest eigenvalue of the block leverage U H(lam)^{-1} U'."""
    U, _, _ = split(A, B)
    return float(np.linalg.eigvalsh(U @ inv(A.T @ A + lam * L) @ U.T).max())


def affine_basis(n):
    """Orthonormal basis of ker L for L = R'R on an equidistant grid: the affine functions."""
    return np.linalg.qr(np.c_[np.ones(n), np.arange(n)])[0]


def test_lambda_to_infinity_is_the_affine_regression():
    rng = np.random.default_rng(0)
    A = low_rank_design(rng, m=30, r=6, n=8)
    L, n = penalty(8), 8
    B = np.sort(rng.choice(30, 3, replace=False))
    U, A_O, _ = split(A, B)
    G, Gm = A.T @ A, A_O.T @ A_O
    Z = affine_basis(n)
    assert matrix_rank(G) == 6 and matrix_rank(Gm) == 6
    assert_allclose(L @ Z, 0, atol=1e-10)
    GZ, GmZ = Z.T @ G @ Z, Z.T @ Gm @ Z
    alpha = U @ Z
    K_inf = alpha @ inv(GZ) @ alpha.T
    eta_inf = float(np.linalg.eigvalsh(K_inf).max())
    etas = [eta_of(A, L, B, lam) for lam in LAMBDAS]
    assert all(etas[i] >= etas[i + 1] - 1e-12 for i in range(len(etas) - 1))
    assert etas[-1] == pytest.approx(eta_inf, rel=1e-7)
    for trial in range(3):
        q = rng.normal(size=n)
        if trial == 2:
            q = q - Z @ (Z.T @ q)                       # no component along ker L
            limit = 1.0
        else:
            qZ = Z.T @ q
            GZinv_qZ = inv(GZ) @ qZ
            limit = (qZ @ inv(GmZ) @ qZ) / (qZ @ GZinv_qZ)
            w = alpha @ GZinv_qZ
            second = 1 + (w @ solve(np.eye(len(B)) - K_inf, w)) / (qZ @ GZinv_qZ)
            assert second == pytest.approx(limit, rel=1e-9)
            assert 1 <= limit <= 1 / (1 - eta_inf) + 1e-12
        errors = [abs(F2_of(A, L, B, lam, q) - limit) for lam in LAMBDAS]
        assert errors[-1] < errors[1] and errors[-1] < 1e-6


def test_lambda_to_zero_when_the_deletion_drops_rank():
    rng = np.random.default_rng(1)
    A = low_rank_design(rng, m=7, r=6, n=12)            # rank 6; two rows deleted leave rank 5
    L, n = penalty(12), 12
    B = np.sort(rng.choice(7, 2, replace=False))
    U, A_O, _ = split(A, B)
    G, Gm = A.T @ A, A_O.T @ A_O
    assert matrix_rank(G) == 6 and matrix_rank(Gm) == 5
    N, Nminus = null_space(G), null_space(Gm)           # ker G is inside ker G_-
    assert N.shape[1] == 6 and Nminus.shape[1] == 7
    assert np.linalg.norm(Gm @ N) < 1e-10
    N1 = Nminus @ null_space((Nminus.T @ N).T)          # ker G_- orthogonal to ker G: one direction
    assert N1.shape[1] == 1
    E = np.c_[N, N1]
    assert_allclose(E.T @ E, np.eye(7), atol=1e-10)
    Lambda, Lambda_m = N.T @ L @ N, E.T @ L @ E
    Psi = N1.T @ L @ N1 - N1.T @ L @ N @ inv(Lambda) @ N.T @ L @ N1
    assert np.linalg.eigvalsh(Lambda).min() > 0 and np.linalg.eigvalsh(Psi).min() > 0
    Gpinv, Gmpinv = np.linalg.pinv(G), np.linalg.pinv(Gm)
    # (b1) a component in ker G: a finite limit above 1
    q = N @ rng.normal(size=6) + rng.normal(size=n)
    assert np.linalg.norm(N.T @ q) > 1e-3
    c, cN = E.T @ q, N.T @ q
    limit = np.sqrt((c @ inv(Lambda_m) @ c) / (cN @ inv(Lambda) @ cN))
    assert limit > 1 + 1e-3
    assert abs((inv(Lambda_m) @ c)[-1]) > 1e-3
    assert abs(N1.T @ q - N1.T @ L @ N @ inv(Lambda) @ N.T @ q) > 1e-3
    errors = [abs(F2_of(A, L, B, lam, q) - limit ** 2) for lam in (1e-4, 1e-5, 1e-6)]
    assert errors[2] < errors[0] / 50 and errors[2] < 1e-4 * limit ** 2
    # (b1) the limit is 1 exactly when N1' Lambda_-^{-1} P_- q = 0
    q_one = E @ Lambda_m @ np.r_[rng.normal(size=6), 0.0]
    assert np.linalg.norm(N.T @ q_one) > 1e-3
    assert abs((inv(Lambda_m) @ (E.T @ q_one))[-1]) < 1e-10
    assert_allclose(N1.T @ q_one, N1.T @ L @ N @ inv(Lambda) @ N.T @ q_one, atol=1e-10)
    assert F2_of(A, L, B, 1e-6, q_one) == pytest.approx(1.0, abs=1e-5)
    # (b2) no component in ker G but one along N1: F grows like c_q lam^{-1/2}
    q2 = N1[:, 0]
    assert np.linalg.norm(N.T @ q2) < 1e-10
    c_q = np.sqrt((q2 @ N1 @ inv(Psi) @ N1.T @ q2) / (q2 @ Gpinv @ q2))
    scaled = np.array([np.sqrt(lam * F2_of(A, L, B, lam, q2)) for lam in (1e-5, 1e-6, 1e-7)])
    assert np.all(np.diff(np.abs(scaled - c_q)) < 0)
    assert scaled[-1] == pytest.approx(c_q, rel=1e-3)
    # (b3) orthogonal to ker G_-: the variance-inflation factor of the unpenalised estimator
    q3 = rng.normal(size=n)
    q3 = q3 - Nminus @ (Nminus.T @ q3)
    assert F2_of(A, L, B, 1e-8, q3) == pytest.approx((q3 @ Gmpinv @ q3) / (q3 @ Gpinv @ q3), rel=1e-6)
    # the block leverage tends to 1
    assert np.linalg.eigvalsh(U @ Gpinv @ U.T).max() == pytest.approx(1.0, abs=1e-10)
    etas = [eta_of(A, L, B, lam) for lam in (1e-1, 1e-3, 1e-5)]
    assert etas[0] < etas[1] < etas[2] and abs(etas[2] - 1) < 1e-4


def test_lambda_to_zero_when_the_deletion_keeps_rank():
    rng = np.random.default_rng(2)
    A = low_rank_design(rng, m=10, r=6, n=12)           # rank 6, kept after two rows are deleted
    L, n = penalty(12), 12
    B = np.sort(rng.choice(10, 2, replace=False))
    U, A_O, _ = split(A, B)
    G, Gm = A.T @ A, A_O.T @ A_O
    assert matrix_rank(G) == 6 and matrix_rank(Gm) == 6
    N = null_space(G)
    assert np.linalg.norm(Gm @ N) < 1e-10 and null_space(Gm).shape[1] == 6
    Gpinv, Gmpinv = np.linalg.pinv(G), np.linalg.pinv(Gm)
    # (b1) with N1 empty: the limit is 1 for every q with a component in ker A
    q = N @ rng.normal(size=6) + rng.normal(size=n)
    assert np.linalg.norm(N.T @ q) > 1e-3
    assert F2_of(A, L, B, 1e-7, q) == pytest.approx(1.0, abs=1e-6)
    # (b3) the variance-inflation factor of the unpenalised estimator
    q3 = rng.normal(size=n)
    q3 = q3 - N @ (N.T @ q3)
    assert F2_of(A, L, B, 1e-9, q3) == pytest.approx((q3 @ Gmpinv @ q3) / (q3 @ Gpinv @ q3), rel=1e-6)
    eta_limit = float(np.linalg.eigvalsh(U @ Gpinv @ U.T).max())
    assert eta_limit < 1
    etas = [eta_of(A, L, B, lam) for lam in (1e-1, 1e-3, 1e-5, 1e-7)]
    assert etas[0] < etas[1] < etas[2] < etas[3] and abs(etas[3] - eta_limit) < 1e-6


def test_lambda_to_zero_in_a_full_rank_design():
    rng = np.random.default_rng(3)
    A = low_rank_design(rng, m=10, r=8, n=8)            # A'A = I
    L = penalty(8)
    B = np.sort(rng.choice(10, 3, replace=False))
    U, A_O, _ = split(A, B)
    G, Gm = A.T @ A, A_O.T @ A_O
    assert matrix_rank(G) == 8 and matrix_rank(Gm) == 7
    Nm = null_space(Gm)                                   # ker G_-: one direction
    # (b2) along ker G_- (and outside ker G = {0}): F grows like c_q lam^{-1/2}
    q1 = Nm[:, 0]
    c_q = np.sqrt(1.0 / (q1 @ (L @ q1)))
    assert np.sqrt(1e-9 * F2_of(A, L, B, 1e-9, q1)) == pytest.approx(c_q, rel=1e-4)
    # (b3) orthogonal to ker G_-: the variance-inflation factor of the unpenalised estimator
    q = rng.normal(size=8)
    q = q - Nm @ (Nm.T @ q)
    limit = (q @ np.linalg.pinv(Gm) @ q) / (q @ q)
    assert limit > 1
    assert F2_of(A, L, B, 1e-9, q) == pytest.approx(limit, rel=1e-6)     # approach O(sqrt(lam))
    assert eta_of(A, L, B, 1e-9) == pytest.approx(1.0, abs=1e-8)


# ---- closed-form example of non-monotonicity --------------------------------------------------------

def test_closed_form_counterexample():
    A = np.array([[1.0, 2.0, 0.0], [2.0, 2.0, 2.0], [0.0, 0.0, 1.0], [0.0, 1.0, 1.0]])
    L = penalty(3)
    B = np.array([1])                                    # the row (2, 2, 2)
    _, A_O, _ = split(A, B)
    q = np.array([0.0, 1.0, 0.0])

    def closed(lam):
        return 1 + 36 * (3 * lam - 1) ** 2 / ((3 * lam + 14) * (42 * lam + 1))

    def derivative(lam):
        return 24300 * (3 * lam - 1) * (3 * lam + 1) / ((3 * lam + 14) ** 2 * (42 * lam + 1) ** 2)

    for lam in (0.01, 0.1, 1 / 3, 0.5, 1.0, 3.0, 20.0):
        assert q @ inv(A.T @ A + lam * L) @ q == pytest.approx((3 * lam + 14) / (25 * (6 * lam + 1)), rel=1e-12)
        assert q @ inv(A_O.T @ A_O + lam * L) @ q == pytest.approx((3 * lam + 2) / (42 * lam + 1), rel=1e-12)
        assert F2_of(A, L, B, lam, q) == pytest.approx(closed(lam), rel=1e-12)
        step = 1e-6
        assert (closed(lam + step) - closed(lam - step)) / (2 * step) == pytest.approx(derivative(lam), rel=1e-5, abs=1e-5)
    grid = np.logspace(-3, 3, 20001)
    F2 = closed(grid)
    at_min = int(np.argmin(F2))
    assert F2[at_min] == pytest.approx(1.0, abs=1e-7) and abs(grid[at_min] - 1 / 3) < 1.2e-4
    assert np.all(np.diff(F2[:at_min + 1]) < 0) and np.all(np.diff(F2[at_min:]) > 0)
    assert closed(1e-9) == pytest.approx(25 / 7, rel=1e-6) and closed(1e9) == pytest.approx(25 / 7, rel=1e-6)
    # the neighbouring cases of the example
    q1 = np.array([1.0, 0.0, 0.0])
    assert F2_of(A, L, B, 1e-9, q1) == pytest.approx(225 / 29, rel=1e-6)
    assert F2_of(A, L, B, 1e9, q1) == pytest.approx(425 / 371, rel=1e-6)
    assert F2_of(np.eye(3), L, B, 1e-9, q1) == pytest.approx(1.0, abs=1e-6)
    assert F2_of(np.eye(3), L, B, 1e9, q1) == pytest.approx(6 / 5, rel=1e-6)
    for lam in (0.3, 1.0, 4.0):
        assert F2_of(np.eye(3), L, B, lam, q1) == pytest.approx((1 + 6 * lam) / (1 + 5 * lam), rel=1e-10)


# ---- data-driven smoothing parameter ----------------------------------------------------------------

def test_selection_term_of_a_data_driven_parameter():
    """Theorem 2 describes a fixed smoothing parameter; after a parameter chosen on the same
    data the noise part of the shift need not have mean zero (the selection term)."""
    setup = sim.CellSetup("nss_normal")
    A, L = setup.A, setup.L
    rows = band_rows(setup.taus, 9)
    q = setup.grid.node(9.5)
    rng = np.random.default_rng(sim.SEED)
    z_clean = A @ setup.d_star
    noise_part = {"loocv": [], "fixed": []}
    for _ in range(1500):
        z = z_clean + rng.normal(0.0, 0.02, size=len(A))
        for mode in ("loocv", "fixed"):
            lam = loocv_lambda_fast(A, z, L, sim.SIM_LAMBDA_GRID)[0] if mode == "loocv" else 1e4
            d = diagnose(A, z, L, lam, rows, q)
            noise_part[mode].append(d.shift_q - q @ shift_decomposition(A, L, d, d_star=setup.d_star).predicted)
    zstat = {mode: float(np.mean(x) / (np.std(x, ddof=1) / np.sqrt(len(x)))) for mode, x in noise_part.items()}
    assert abs(zstat["fixed"]) < 4
    assert abs(zstat["loocv"]) > 3.5


def _phi(x):
    return np.exp(-0.5 * np.asarray(x, float) ** 2) / np.sqrt(2.0 * np.pi)


def _norm_sf(x):
    return 0.5 * np.array([erfc(xi / np.sqrt(2.0)) for xi in np.atleast_1d(x)])


def test_the_first_probability_bound_of_the_selection_term_is_false():
    """For a threshold selector the selection term of the scalar problem is phi(tau) times a
    difference of two values of N; the bound sigma sqrt(m) sum_k ||N(lambda_k)'q|| p_k is
    violated for tail events, the bound with sqrt(p_k (1 - p_k)) and without sqrt(m) holds."""
    A, L, q = np.array([[1.0], [1.0]]), np.array([[1.0]]), np.array([1.0])

    def N(lam):
        """N(lam) = H_-^{-1} A_O' E_O - H^{-1} A' with H_- = 1 + lam and A_O = (1)."""
        out = np.zeros((1, 2))
        out[0, 0] = 1.0 / (1.0 + lam)
        return out - solve(A.T @ A + lam * L, A.T)                         # 1 x 2

    lam1 = 0.1
    ratio = {}
    for tau, lam2 in ((4.0, 1e7), (6.0, 1e13), (8.0, 1e17)):      # lam2 large enough not to matter
        term = _phi(tau) * (N(lam1)[0, 0] - N(lam2)[0, 0])
        p1 = float(_norm_sf(tau)[0])
        norms = [float(np.linalg.norm(N(lam).T @ q)) for lam in (lam1, lam2)]
        false_bound = np.sqrt(2.0) * (norms[0] * p1 + norms[1] * (1.0 - p1))
        bound = norms[0] * np.sqrt(p1 * (1.0 - p1)) + norms[1] * np.sqrt((1.0 - p1) * p1)
        ratio[tau] = term / false_bound
        if tau == 4.0:
            assert term == pytest.approx(5.7935e-5, abs=2e-8)
        assert term < bound
    # the ratio grows like tau / sqrt(2 (lam1^2 + 2 lam1 + 2)): the false bound is not repairable
    assert ratio[4.0] == pytest.approx(2.000, abs=0.005) and ratio[8.0] > ratio[6.0] > ratio[4.0] > 1.0
    lam2 = 1e7
    rng = np.random.default_rng(20261204)
    eps = rng.normal(size=(4_000_000, 2))
    picked = np.where((eps[:, 0] > 4.0)[:, None], N(lam1), N(lam2))          # v(lambda_hat), draw by draw
    draws = np.einsum("ij,ij->i", picked, eps)
    estimate, error = float(draws.mean()), float(draws.std() / np.sqrt(len(draws)))
    assert abs(estimate - 5.7935e-5) < 4 * error and estimate > 2.8966e-5 + 5 * error


@pytest.mark.parametrize("seed", SEEDS)
def test_selection_term_obey_the_probability_bound(seed):
    """c = E[eps 1_S] = Cov(eps, 1_S) satisfies c' c <= sigma^2 p (1 - p); hence the selection
    term is at most sigma sum_k ||N(lambda_k)'q|| sqrt(p_k (1 - p_k)) for any finite selector."""
    from scipy.stats import norm
    rng = np.random.default_rng(1000 + seed)
    m, n = int(rng.integers(3, 9)), int(rng.integers(2, 7))
    A = rng.normal(size=(m, n))
    X = rng.normal(size=(n, n))
    L = X.T @ X
    B = rng.choice(m, int(rng.integers(1, min(m, 3) + 1)), replace=False)
    keep = np.setdiff1d(np.arange(m), B)
    sigma = float(np.exp(rng.uniform(-1, 1)))
    q = rng.normal(size=n)
    lams = np.exp(rng.uniform(-4, 6, size=4))
    edges = np.r_[-np.inf, np.sort(rng.normal(size=3)), np.inf]
    direction = rng.normal(size=m)
    direction /= np.linalg.norm(direction)
    total = bound = 0.0
    for lam, low, high in zip(lams, edges[:-1], edges[1:]):
        H = A.T @ A + lam * L
        Hm = H - A[B].T @ A[B]
        if np.linalg.eigvalsh(Hm).min() <= 1e-10 * np.linalg.eigvalsh(Hm).max():
            continue
        N = -solve(H, A.T)                      # n x m: H_-^{-1} A_O' E_O - H^{-1} A'
        N[:, keep] += solve(Hm, A[keep].T)
        v = N.T @ q
        c = sigma * float(_phi(low) - _phi(high)) * direction
        p = float(norm.cdf(high) - norm.cdf(low))
        assert c @ c <= sigma ** 2 * p * (1.0 - p) + 1e-15
        total += v @ c
        bound += np.linalg.norm(v) * np.sqrt(p * (1.0 - p))
    assert abs(total) <= bound + 1e-12


# ---- further statements ----------------------------------------------------------------------------

def test_positive_semidefinite_penalty_is_needed_for_the_inequalities():
    # Corollary, items 1 and 3: retained row (1, 0), deleted row (2, 0), L indefinite
    A, L, lam = np.array([[1.0, 0.0], [2.0, 0.0]]), np.diag([-0.5, 1.0]), 1.0
    A_O, U = A[:1], A[1:]
    G, Gm = A.T @ A, A_O.T @ A_O
    H, Hm = G + lam * L, Gm + lam * L
    assert min(np.linalg.eigvalsh(Hm)) > 0 and min(np.linalg.eigvalsh(H)) > 0  # (H) holds
    assert np.trace(solve(H, G)) - np.trace(solve(Hm, Gm)) == pytest.approx(-8 / 9, rel=1e-12)
    W_B = np.array([[0.0, 1.0]]) - U @ solve(H, A.T)
    M = np.eye(1) - U @ solve(H, U.T)
    assert solve(M, W_B @ W_B.T)[0, 0] == pytest.approx(17 / 9, rel=1e-12)  # the budget exceeds b = 1
    # Propositions 7 and 8: n = 1, m = 2, A = (1, 1)', L = -1, lambda = 1/4, B = {1}
    C = 1 / 0.75 - 1 / 1.75
    assert C == pytest.approx(16 / 21, rel=1e-12)
    variance_of_shift = C * (1 - 0.25 * C * (-1.0))
    assert variance_of_shift == pytest.approx(400 / 441, rel=1e-12) and variance_of_shift > C
    assert 1 / 0.75 ** 2 == pytest.approx(16 / 9, rel=1e-12) and 16 / 9 > 1 / 0.75
    # Proposition 10: L = diag(1, -1), A_O = (0, 2): ker G_- cap ker L = {0}, but H_-(s) is not
    # positive for all s > 0
    L3, Gm3 = np.diag([1.0, -1.0]), np.diag([0.0, 4.0])
    assert matrix_rank(L3) == 2
    smallest = np.array([np.linalg.eigvalsh(Gm3 + s * L3).min() for s in (0.5, 1.0, 3.0, 4.5)])
    assert (smallest[:3] > 0).all() and smallest[3] < 0


def test_downdate_criterion_without_the_standing_hypothesis():
    rng = np.random.default_rng(3)
    ties = 0
    for _ in range(400):
        n = int(rng.integers(1, 6))
        Q, _ = np.linalg.qr(rng.normal(size=(n, n)))
        spectrum = rng.normal(size=n) * 10.0 ** rng.uniform(-1, 2, size=n)
        H = (Q * spectrum) @ Q.T
        U = rng.normal(size=(int(rng.integers(1, 4)), n))
        Hm = H - U.T @ U
        scale = np.abs(spectrum).max()
        pd_H = np.linalg.eigvalsh(H).min() > 1e-12 * scale
        pd_Hm = np.linalg.eigvalsh(Hm).min() > 1e-12 * scale
        if not pd_H:
            assert not pd_Hm  # H_- < H
            continue
        eta = np.linalg.eigvalsh(U @ solve(H, U.T)).max()
        if abs(eta - 1) < 1e-9:
            ties += 1
            continue
        assert pd_Hm == (eta < 1)
    assert ties < 10


def test_variance_can_fall_to_zero_and_the_limit_can_be_one_above_one():
    # Proposition 8 (iii): A = ((1, 0); (1, 0); (0, 1)), L = I_2, lambda = 1, B = {3}, q = e_2
    A = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    L, B, q = np.eye(2), np.array([2]), np.array([0.0, 1.0])
    _, A_O, _ = split(A, B)
    H, Hm = A.T @ A + L, A_O.T @ A_O + L
    var_T = q @ inv(H) @ (A.T @ A) @ inv(H) @ q
    var_Tm = q @ inv(Hm) @ (A_O.T @ A_O) @ inv(Hm) @ q
    assert var_T == pytest.approx(0.25, rel=1e-12) and var_Tm == pytest.approx(0.0, abs=1e-14)
    # Proposition 10 (a): A = I_3, L = diag(0, 1, 1), B = {3}, q = (1, 0, 1)': limit 1, F > 1 before
    A3, L3, B3, q3 = np.eye(3), np.diag([0.0, 1.0, 1.0]), np.array([2]), np.array([1.0, 0.0, 1.0])
    for lam in (0.1, 1.0, 10.0, 1e3):
        value = F2_of(A3, L3, B3, lam, q3)
        assert value == pytest.approx((1 + lam ** -1) / (1 + (1 + lam) ** -1), rel=1e-12)
        assert value > 1
    assert F2_of(A3, L3, B3, 1e6, q3) == pytest.approx(1.0, abs=1e-11)


def test_selection_term_vanishes_for_a_symmetric_rule_that_depends_on_the_noise():
    """The term vanishes whenever E[eps | lambda_hat] = 0, also for selectors that depend on
    eps; the rule 'lambda_1 if |eps_1| > 1' is such a selector.  The noise is Gaussian here, so
    its law is symmetric about the origin, which the even rule needs (the counterexample is in
    test_the_even_rule_needs_a_noise_law_symmetric_about_the_origin)."""
    from scipy.stats import norm
    rng = np.random.default_rng(20261205)
    draws = rng.normal(size=(2_000_000, 2))
    select = np.abs(draws[:, 0]) > 1.0
    assert select.mean() == pytest.approx(2 * norm.sf(1.0), abs=2e-3)       # the selector is spread
    assert np.cov(select.astype(float), draws[:, 0] ** 2)[0, 1] == pytest.approx(2 * norm.pdf(1.0), abs=5e-3)  # and not independent
    c_1, c_2 = draws[select].mean(axis=0), draws[~select].mean(axis=0)
    for estimate, error in ((c_1, draws[select].std(axis=0) / np.sqrt(select.sum())),
                            (c_2, draws[~select].std(axis=0) / np.sqrt((~select).sum()))):
        assert np.all(np.abs(estimate) < 4 * error)                          # E[eps | lambda_hat] = 0
    v_1, v_2 = np.array([0.6, -0.4]), np.array([0.1, 0.3])                  # two values of N(lambda)' q
    term = np.where(select, draws @ v_1, draws @ v_2)
    assert abs(term.mean()) < 4 * term.std() / np.sqrt(len(term))           # so the selection term is zero


def test_conditional_unbiasedness_for_every_q_does_not_force_a_zero_conditional_mean():
    """N(lambda_1) E[eps | S_1] = 0 with E[eps | S_1] != 0, although N has full row rank n;
    the equivalence would need column rank m."""
    from scipy.stats import norm
    A, L, lam = np.array([[1.0], [1.0]]), np.array([[1.0]]), 1.0
    H, Hm = A.T @ A + lam * L, A[:1].T @ A[:1] + lam * L
    retained = np.array([[1.0, 0.0]])                                       # E_O: the first bond is kept
    N = solve(Hm, A[:1].T) @ retained - solve(H, A.T)                       # the operator of the noise part
    assert_allclose(N.ravel(), np.array([1.0, -2.0]) / 6.0)
    assert matrix_rank(N) == 1 == N.shape[0]                                 # "full row rank n"
    weight, threshold = np.array([2.0, 1.0]), 1.0                            # rule: lambda_1 if 2 eps_1 + eps_2 > 1
    kappa = norm.pdf(threshold / np.sqrt(5.0)) / (np.sqrt(5.0) * norm.sf(threshold / np.sqrt(5.0)))
    conditional_mean = kappa * weight
    assert kappa == pytest.approx(0.4931, abs=1e-4)
    assert np.linalg.norm(conditional_mean) > 1
    assert np.allclose(N @ conditional_mean, 0.0, atol=1e-15)
    rng = np.random.default_rng(7)
    draws = rng.normal(size=(4_000_000, 2))
    selected = draws @ weight > threshold
    assert np.allclose(draws[selected].mean(axis=0), conditional_mean, atol=4e-3)
    assert abs((draws[selected] @ N.ravel()).mean()) < 4 * (draws[selected] @ N.ravel()).std() / np.sqrt(selected.sum())


def test_a_priori_bound_covers_at_its_nominal_level():
    """The a priori bound of the manuscript: |q'delta_B| <= |q'delta_bias| + u * scale with
    scale = sigma ||q||_H^-1 sqrt(F^2 - 1) holds with probability at least Phi(u) - Phi(-u) for
    Gaussian errors and at least 1 - u^-2 in general."""
    from scipy.stats import norm
    rng = np.random.default_rng(11)
    m, n, lam, sigma, B = 16, 8, 0.4, 0.3, [1, 6, 10]
    A = coupon_design(rng, m, n)
    R = np.diff(np.eye(n), n=2, axis=0)
    L = R.T @ R
    retained = np.delete(A, B, axis=0)
    H, Hm = A.T @ A + lam * L, retained.T @ retained + lam * L
    C = inv(Hm) - inv(H)
    d_star, q = rng.normal(size=n), rng.normal(size=n)
    v, v_minus = q @ solve(H, q), q @ solve(Hm, q)
    scale = sigma * np.sqrt(v_minus - v)                            # sigma ||q||_H^-1 sqrt(F^2 - 1)
    assert scale > 0
    N = solve(Hm, retained.T) @ np.delete(np.eye(m), B, axis=0) - solve(H, A.T)   # delta_B = N z
    bias = -lam * C @ (L @ d_star)
    assert_allclose(N @ (A @ d_star), bias, rtol=1e-9, atol=1e-12)       # the shift is bias plus noise
    assert sigma ** 2 * np.linalg.norm(N.T @ q) ** 2 <= scale ** 2 * (1 + 1e-12)
    heavy = rng.standard_t(5, size=(400_000, m)) * sigma / np.sqrt(5 / 3)
    for noise, floor in ((rng.normal(size=(400_000, m)) * sigma, lambda u: 2 * norm.cdf(u) - 1),
                         (heavy, lambda u: 1 - u ** -2)):
        shift = (noise @ N.T + bias) @ q
        for u in (1.0, 1.96, 2.576):
            nominal = floor(u)
            assert np.mean(np.abs(shift) <= abs(q @ bias) + u * scale) >= \
                nominal - 4 * np.sqrt(nominal * (1 - nominal) / len(shift))

    # where the variance bound is attained, the coverage equals the nominal level: the design of
    # the remark on equality (a bond loading on every knot is deleted; C q is a multiple of the
    # constant vector, so L C q = 0 and the bias part is zero)
    unit = np.ones(3)
    A4, lam4 = np.vstack([np.eye(3), unit]), 0.7
    R4 = np.array([[1.0, -2.0, 1.0]])
    L4 = R4.T @ R4
    H4, Hm4 = A4.T @ A4 + lam4 * L4, A4[:3].T @ A4[:3] + lam4 * L4
    # delta_B = N4 z with the fourth bond deleted: its column is filled with zeros
    N4 = np.hstack([solve(Hm4, A4[:3].T), np.zeros((3, 1))]) - solve(H4, A4.T)
    d4 = rng.normal(size=3)
    assert np.allclose(N4 @ (A4 @ d4), 0.0, atol=1e-12)             # the bias part is zero
    q4 = rng.normal(size=3)
    v4, v_minus4 = q4 @ solve(H4, q4), q4 @ solve(Hm4, q4)
    scale4 = sigma * np.sqrt(v_minus4 - v4)
    assert sigma * np.linalg.norm(N4.T @ q4) == pytest.approx(scale4, rel=1e-10)
    shift4 = rng.normal(size=(400_000, 4)) @ (sigma * N4.T @ q4)
    for u in (1.0, 1.96, 2.576):
        nominal = 2 * norm.cdf(u) - 1
        assert abs(np.mean(np.abs(shift4) <= u * scale4) - nominal) < 4 * np.sqrt(nominal * (1 - nominal) / len(shift4))


def test_the_even_rule_needs_a_noise_law_symmetric_about_the_origin():
    """Under the model alone (mean zero, covariance sigma^2 I) an even rule does not give a zero
    selection term; the law of eps has to be symmetric about the origin.  Counterexample:
    eps_1 = X - 1 with X ~ Exp(1), eps_2 ~ N(0, 1) independent."""
    rng = np.random.default_rng(20261212)
    lam_1, lam_2, draws = 0.5, 5.0, 4_000_000
    first = lambda lam: 1.0 / ((1 + lam) * (2 + lam))       # N(lambda) of the scalar problem, q = 1
    second = lambda lam: -(1 + lam) / ((1 + lam) * (2 + lam))
    symmetric = rng.normal(size=(draws, 2))
    asymmetric = np.column_stack([rng.exponential(size=draws) - 1.0, rng.normal(size=draws)])
    expected_asymmetric = (first(lam_1) - first(lam_2)) * 2 * np.exp(-2.0)   # E[eps_1 1{|eps_1| > 1}] = 2 e^-2
    assert expected_asymmetric == pytest.approx(0.0657, abs=1e-4)
    for noise, expected in ((symmetric, 0.0), (asymmetric, expected_asymmetric)):
        assert np.allclose(noise.mean(axis=0), 0.0, atol=4e-3) and np.allclose(noise.std(axis=0), 1.0, rtol=4e-3)
        select = np.abs(noise[:, 0]) > 1.0                           # even rule: lambda_1 if |eps_1| > 1
        term = (np.where(select, first(lam_1), first(lam_2)) * noise[:, 0]
                + np.where(select, second(lam_1), second(lam_2)) * noise[:, 1])
        assert term.mean() == pytest.approx(expected, abs=4 * term.std() / np.sqrt(draws))

    # uncorrelated components are not enough either: eps_2 = (eps_1^2 - 1)/sqrt(2) has mean zero,
    # unit variance and zero correlation with eps_1, but E[eps_2 | |eps_1| > 1] = phi(1)/(sqrt(2) Phibar(1))
    from scipy.stats import norm
    standard = rng.normal(size=draws)
    dependent = np.column_stack([standard, (standard ** 2 - 1.0) / np.sqrt(2.0)])
    select = np.abs(dependent[:, 0]) > 1.0
    conditional = dependent[select, 1].mean()
    assert conditional == pytest.approx(norm.pdf(1.0) / (np.sqrt(2.0) * norm.sf(1.0)), abs=4e-3)
    assert abs(np.corrcoef(dependent.T)[0, 1]) < 1e-3
