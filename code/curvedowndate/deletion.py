"""Band deletion at a fixed smoothing parameter: exact downdate identities.

Notation for the target z = y - b and a block of rows B with U = A[B]:
    H      = A' A + lam L          normal matrix, full sample
    d_hat  = H^{-1} A' z           Tikhonov estimate
    H_-    = H - U' U              normal matrix without the block
    d_-    = H_-^{-1} (A' z - U' z_B)
    r_B    = z_B - U d_hat         residuals of the deleted instruments
    K      = U H^{-1} U',  M = I - K
"""
from dataclasses import dataclass

import numpy as np
from scipy.integrate import quad_vec
from scipy.linalg import cho_factor, solve_triangular

from .estimators import fit, normal_matrix, solve_spd


def band_rows(maturity_years, low, width=1.0):
    """Rows whose remaining maturity lies in [low, low + width)."""
    tau = np.asarray(maturity_years, float)
    return np.where((tau >= low) & (tau < low + width))[0]


def refit(A, target, lam, L, rows):
    """(H_-, d_-): normal matrix and estimate after dropping `rows`, lam unchanged."""
    keep = np.setdiff1d(np.arange(A.shape[0]), np.asarray(rows, int))
    Ak = A[keep]
    H_minus = normal_matrix(Ak, lam, L)
    return H_minus, solve_spd(H_minus, Ak.T @ target[keep])


def block_gram(H, U):
    """K = U H^{-1} U' through the Cholesky factor of H, and eta = lambda_max(K)."""
    C = np.tril(cho_factor(H, lower=True, check_finite=False)[0])
    X = solve_triangular(C, U.T, lower=True, check_finite=False)
    return X.T @ X, float(np.linalg.norm(X, 2) ** 2)


@dataclass
class Deletion:
    """Diagnostics of one deletion for one linear functional q' d."""
    rows: np.ndarray
    q: np.ndarray
    lam: float
    H: np.ndarray
    H_minus: np.ndarray
    d_hat: np.ndarray
    d_minus: np.ndarray
    U: np.ndarray
    z_B: np.ndarray
    K: np.ndarray
    eta: float
    v: float
    v_minus: float
    r_B: np.ndarray

    @property
    def b(self) -> int:
        return len(self.rows)

    @property
    def shift(self) -> np.ndarray:
        return self.d_minus - self.d_hat

    @property
    def shift_q(self) -> float:
        return float(self.q @ self.shift)

    @property
    def variance_added(self) -> float:
        return self.v_minus - self.v

    @property
    def F(self) -> float:
        """Information-loss factor: conditional sd after / before the deletion."""
        return float(np.sqrt(self.v_minus / self.v))

    @property
    def uniform_bound(self) -> float:
        return 1.0 / np.sqrt(1.0 - self.eta)

    @property
    def M(self) -> np.ndarray:
        return np.eye(self.b) - self.K

    @property
    def budget(self) -> float:
        """r_B' M^{-1} r_B, the residual-dependent factor of the certificate."""
        r = self.r_B
        return float(r @ solve_spd(self.M, r))

    @property
    def certificate(self) -> float:
        return float(np.sqrt(max(self.variance_added, 0.0) * self.budget))

    @property
    def cos(self) -> float:
        """Cosine of the angle between U H^{-1} q and r_B in the M^{-1} metric."""
        M = self.M
        a = self.U @ solve_spd(self.H, self.q)
        Ma = solve_spd(M, a)
        Mr = solve_spd(M, self.r_B)
        den = np.sqrt(float(a @ Ma) * float(self.r_B @ Mr))
        return float(a @ Mr) / den if den > 0 else np.nan

    @property
    def heldout_pricing_error(self) -> float:
        """RMSE of the deleted instruments' prices under the reduced fit."""
        e = self.z_B - self.U @ self.d_minus
        return float(np.sqrt(np.mean(e ** 2)))


def diagnose(A, target, L, lam, rows, q, base=None):
    """Deletion diagnostics; `base` may carry a precomputed (H, d_hat) at the same lam."""
    rows = np.asarray(rows, int)
    q = np.asarray(q, float)
    H, d_hat = fit(A, target, lam, L) if base is None else base
    H_minus, d_minus = refit(A, target, lam, L, rows)
    U = A[rows]
    K, eta = block_gram(H, U)
    return Deletion(
        rows=rows, q=q, lam=lam, H=H, H_minus=H_minus, d_hat=d_hat, d_minus=d_minus,
        U=U, z_B=target[rows], K=K, eta=eta,
        v=float(q @ solve_spd(H, q)), v_minus=float(q @ solve_spd(H_minus, q)),
        r_B=target[rows] - U @ d_hat,
    )


@dataclass
class ShiftDecomposition:
    """Exact split of the deletion shift under the model z = A d_star + eps:

        r_B         = r_bias + W_B @ eps
        d_- - d_hat  = predicted + noise_op @ eps
    """
    r_bias: np.ndarray
    predicted: np.ndarray
    W_B: np.ndarray
    noise_op: np.ndarray

    @property
    def noise_cov_operator(self) -> np.ndarray:
        """Cov(d_- - d_hat) / sigma^2 for Cov(eps) = sigma^2 I."""
        return self.noise_op @ self.noise_op.T


def shift_decomposition(A, L, deletion, d_star=None):
    """Bias/noise split of the deletion shift; without d_star the plug-in d_hat is used."""
    d = deletion.d_hat if d_star is None else d_star
    U, H, H_minus, rows = deletion.U, deletion.H, deletion.H_minus, deletion.rows
    r_bias = deletion.lam * (U @ solve_spd(H, L @ d))
    predicted = -solve_spd(H_minus, U.T @ r_bias)
    selector = np.zeros((len(rows), A.shape[0]))
    selector[np.arange(len(rows)), rows] = 1.0
    W_B = selector - U @ solve_spd(H, A.T)
    noise_op = -solve_spd(H_minus, U.T @ W_B)
    return ShiftDecomposition(r_bias, predicted, W_B, noise_op)


@dataclass
class RetunedShift:
    total: np.ndarray
    deletion_effect: np.ndarray
    retuning_effect: np.ndarray


def retuned_shift(A, target, L, lam, lam_new, rows):
    """d_-(lam_new) - d_hat(lam) = [d_-(lam) - d_hat(lam)] + [d_-(lam_new) - d_-(lam)],
    the second bracket being -integral_lam^lam_new H_-(s)^{-1} L d_-(s) ds."""
    _, d_hat = fit(A, target, lam, L)
    _, d_minus = refit(A, target, lam, L, rows)
    _, d_minus_new = refit(A, target, lam_new, L, rows)

    def integrand(u):  # s = lam * e^u,  ds = s du
        s = lam * np.exp(u)
        Hs, ds = refit(A, target, s, L, rows)
        return s * solve_spd(Hs, L @ ds)

    integral = (quad_vec(integrand, 0.0, np.log(lam_new / lam), epsabs=1e-14, epsrel=1e-12)[0]
                if lam_new != lam else np.zeros(A.shape[1]))
    return RetunedShift(
        total=d_minus_new - d_hat,
        deletion_effect=d_minus - d_hat,
        retuning_effect=-integral,
    )
