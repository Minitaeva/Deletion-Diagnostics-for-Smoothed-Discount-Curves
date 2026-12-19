"""Known-truth simulation behind the block-deletion diagnostics (docs/PREREGISTRATION_MC.md)."""
import numpy as np
from scipy.stats import t as student_t

from .calendar import future_cashflows
from .deletion import band_rows, diagnose, refit, shift_decomposition
from .estimators import fit, solve_spd
from .grid import DEFAULT_GRID
from .legacy import load_snapshot
from .parametric import fit_ns, nss_zero_rate
from .spectral import loocv_lambda_fast, spectral_basis

BASE_DATE = "2026-10-19"
NS_TAU = 2.0
NS_BETAS = {
    "nss_normal": (4.0, -2.5, 2.5),
    "nss_flat": (2.5, -0.5, 0.0),
    "nss_inverted": (2.3, 1.5, 1.0),
}
TRUTHS = ("nss_normal", "nss_flat", "nss_inverted", "hump", "empirical")
NOISES = ("gauss02", "gauss05", "gauss10", "hetero", "t05")
GAUSS_SIGMA = {"gauss02": 0.02, "gauss05": 0.05, "gauss10": 0.10}
DESIGNS = ("full", "thin")
MODES = ("loocv", "oracle")
PRICINGS = ("knot", "continuous")
N_REPLICATES = 2000
SEED = 20261204
N_THIN = 30
#: LOO candidates of the simulation: 0.1 decade spacing from 1e-2 to 1e7
SIM_LAMBDA_GRID = np.r_[0.0, np.logspace(-2, 7, 91)]
ORACLE_GRID = np.logspace(0, 7, 141)

BANDS = range(10)
#: quantities stored for every (replicate, band)
COLUMNS = (
    "n_b", "F", "eta", "v_q", "shift_q", "shift_bp_node", "shift_bp_max", "bias_true_q",
    "plug_q", "noise_q", "noise_var_true", "var_bound", "cos", "certificate", "ratio_cert",
    "lbo_rmse", "insample_rmse", "lam_new", "cv_new", "total_q", "retune_q", "norm_shift",
    "norm_bias_true", "norm_noise", "max_abs_bias_true",
)
#: quantities stored once per replicate
REPLICATE_COLUMNS = ("lam", "sigma_hat", "edf", "cv_full", "m", "curvature", "mse_hat")


def zero_rate_curve(name, t, empirical=None):
    """Continuous zero rate in percent of a truth family; `empirical` = (knots, rates in percent)."""
    t = np.asarray(t, float)
    if name in NS_BETAS:
        return nss_zero_rate(t, NS_BETAS[name])
    if name == "hump":
        return nss_zero_rate(t, NS_BETAS["nss_normal"]) + 0.6 * np.exp(-((t - 3.0) / 1.2) ** 2)
    if name == "empirical":
        knots, rates = empirical
        return np.interp(t, np.r_[0.0, knots, knots[-1] + 10.0], np.r_[rates[0], rates, rates[-1]])
    raise ValueError(name)


def price_curve(ts, amounts, y):
    """Price of a cash-flow stream when the zero rate is the function y (percent)."""
    return float(np.sum(amounts * np.exp(-y(ts) * ts / 100.0)))


def duration(ts, amounts, y):
    p0 = price_curve(ts, amounts, y)
    up = price_curve(ts, amounts, lambda t: y(t) + 0.01)
    down = price_curve(ts, amounts, lambda t: y(t) - 0.01)
    return (down - up) / (2e-4 * p0)


class CellSetup:
    """Everything about a truth family that does not depend on the replicate."""

    def __init__(self, truth, grid=DEFAULT_GRID):
        cs = load_snapshot()[BASE_DATE]
        knots = grid.knots
        if truth == "empirical":
            lam, _ = loocv_lambda_fast(cs.A, cs.target, cs.L)
            rates = -np.log(fit(cs.A, cs.target, lam, cs.L)[1]) / knots * 100.0
            self.empirical = (knots, rates)
        else:
            self.empirical = None
        self.y = lambda t: zero_rate_curve(truth, t, self.empirical)
        self.d_star = np.exp(-self.y(knots) * knots / 100.0)
        self.flows = [future_cashflows(b.maturity, b.coupon_pct, cs.settlement, grid.t_max) for b in cs.bonds]
        self.durations = np.array([duration(*f, self.y) for f in self.flows])
        self.price_knot = cs.b + cs.A @ self.d_star
        self.price_continuous = np.array([price_curve(*f, self.y) for f in self.flows])
        self.A, self.b, self.taus, self.L, self.grid = cs.A, cs.b, cs.maturity_years, cs.L, grid
        self.curvature = float(np.linalg.norm(cs.L @ self.d_star))


def noise_draw(kind, durations, rng):
    """(eps, sd): a price-error vector and the standard deviations it was drawn with."""
    m = len(durations)
    if kind in GAUSS_SIGMA:
        sd = np.full(m, GAUSS_SIGMA[kind])
        return rng.normal(0.0, sd), sd
    if kind == "hetero":
        shape = 1.0 + durations / 4.0
        sd = 0.05 * np.sqrt(shape / shape.mean())
        return rng.normal(0.0, sd), sd
    if kind == "t05":
        sd = np.full(m, 0.05)
        return student_t.rvs(5, size=m, random_state=rng) * np.sqrt(3.0 / 5.0) * sd, sd
    raise ValueError(kind)


def oracle_lambda(A, L, d_star, sd, grid=ORACLE_GRID):
    """lam minimising the true mean-square error of the knot estimates, Sigma = diag(sd^2)."""
    lam_ref = 1e3
    n = A.shape[1]
    from scipy.linalg import cho_factor, solve_triangular
    C = np.tril(cho_factor(A.T @ A + lam_ref * L, lower=True, check_finite=False)[0])
    Cinv = solve_triangular(C, np.eye(n), lower=True, check_finite=False)
    nu, Q = np.linalg.eigh(Cinv @ L @ Cinv.T)
    W = solve_triangular(C, Q, lower=True, trans="T", check_finite=False)
    denom = 1.0 + (grid - lam_ref)[None, :] * np.maximum(nu, 0.0)[:, None]
    Dinv = 1.0 / denom
    AtS = A.T * (sd ** 2)[None, :]
    d_all = W @ (Dinv * (W.T @ (A.T @ (A @ d_star)))[:, None])
    bias2 = np.sum((d_star[:, None] - d_all) ** 2, axis=0)
    var = np.einsum("ki,kl,li->i", Dinv, (W.T @ AtS @ A @ W) * (W.T @ W).T, Dinv)
    return float(grid[int(np.argmin(bias2 + var))])


def run_replicate(setup, noise, design, mode, rng, pricing="knot", weighting="none"):
    """One simulated market snapshot; returns (bands, replicate) arrays of COLUMNS / REPLICATE_COLUMNS.

    `weighting="true"` analyses the whitened problem of Proposition 5 with the true standard
    deviations: the errors then have unit variance and the bounds carry sigma = 1."""
    keep = np.arange(len(setup.taus))
    if design == "thin":
        keep = np.sort(rng.choice(len(keep), N_THIN, replace=False))
    A, b, taus, L, knots = setup.A[keep], setup.b[keep], setup.taus[keep], setup.L, setup.grid.knots
    if pricing == "knot":
        z_clean = b + A @ setup.d_star
    else:
        z_clean = np.array([price_curve(*setup.flows[i], setup.y) for i in keep])
    eps, sd = noise_draw(noise, setup.durations[keep], rng)
    z = z_clean + eps - b  # every routine of the package works with the target y - b
    if weighting == "true":
        A, z, sd = A / sd[:, None], z / sd, np.ones_like(sd)
    elif weighting != "none":
        raise ValueError(weighting)
    lam = (loocv_lambda_fast(A, z, L, SIM_LAMBDA_GRID)[0] if mode == "loocv"
           else oracle_lambda(A, L, setup.d_star, sd))
    H, d_hat = fit(A, z, lam, L)
    e = z - A @ d_hat
    edf = float(np.einsum("ij,ji->i", A, solve_spd(H, A.T)).sum())
    sigma_hat = float(np.sqrt(e @ e / (len(z) - edf)))
    lam_full_cv = float("nan")

    out = np.full((len(BANDS), len(COLUMNS)), np.nan)
    for low in BANDS:
        rows = band_rows(taus, low)
        if len(rows) == 0:
            continue
        t = low + 0.5
        q = setup.grid.node(t)
        d = diagnose(A, z, L, lam, rows, q, base=(H, d_hat))
        true = shift_decomposition(A, L, d, d_star=setup.d_star) if pricing == "knot" else None
        plug = shift_decomposition(A, L, d)
        rec = {
            "n_b": d.b, "F": d.F, "eta": d.eta, "v_q": d.v, "shift_q": d.shift_q,
            "shift_bp_node": float((np.log(d_hat[2 * low]) - np.log(d.d_minus[2 * low])) / t * 1e4),
            "shift_bp_max": float(np.max(np.abs((np.log(d_hat) - np.log(d.d_minus)) / knots)) * 1e4),
            "plug_q": float(q @ plug.predicted),
            "var_bound": d.variance_added * float(np.max(sd) ** 2),
            "cos": d.cos, "certificate": d.certificate,
            "ratio_cert": d.certificate / abs(d.shift_q) if d.shift_q != 0 else np.nan,
            "lbo_rmse": d.heldout_pricing_error,
            "insample_rmse": float(np.sqrt(np.mean(d.r_B ** 2))),
            "norm_shift": float(np.linalg.norm(d.shift)),
        }
        if true is not None:
            noise_op = true.noise_op
            noise_q = d.shift_q - float(q @ true.predicted)
            rec.update({
                "bias_true_q": float(q @ true.predicted), "noise_q": noise_q,
                "noise_var_true": float(q @ (noise_op * (sd ** 2)[None, :]) @ noise_op.T @ q),
                "norm_bias_true": float(np.linalg.norm(true.predicted)),
                "norm_noise": float(np.linalg.norm(d.shift - true.predicted)),
                "max_abs_bias_true": float(np.max(np.abs(true.predicted))),
            })
        if mode == "loocv":
            krows = np.setdiff1d(np.arange(len(z)), rows)
            lam_new, cv_new = loocv_lambda_fast(A[krows], z[krows], L, SIM_LAMBDA_GRID)
            _, d_minus_new = refit(A, z, lam_new, L, rows)
            rec.update({
                "lam_new": lam_new, "cv_new": cv_new,
                "total_q": float(q @ (d_minus_new - d_hat)),
                "retune_q": float(q @ (d_minus_new - d.d_minus)),
            })
        out[low] = [rec.get(name, np.nan) for name in COLUMNS]
    if mode == "loocv":
        lam_full_cv = loocv_lambda_fast(A, z, L, SIM_LAMBDA_GRID)[1]
    mse_hat = (float(np.mean((d_hat - setup.d_star) ** 2)) if pricing == "knot" else np.nan)
    rep = [lam, sigma_hat, edf, lam_full_cv, float(len(z)), setup.curvature, mse_hat]
    return out, np.array(rep)


def cells(stage="main"):
    """Cell list of the main factorial (or of the misspecification layer)."""
    if stage == "main":
        return [(t, n, d, m, "knot") for t in TRUTHS for n in NOISES for d in DESIGNS for m in MODES]
    if stage == "continuous":
        return [(t, "gauss05", "full", "loocv", "continuous") for t in TRUTHS]
    raise ValueError(stage)


def cell_name(cell):
    return "_".join(cell)


# ---- stage B: comparison of the estimators (docs/PREREGISTRATION_MC.md) -----------------------------

ESTIMATORS = ("tikhonov", "ns_fixed", "ns_free")
N_REPLICATES_B = 400
STAGE_B_SEED_OFFSET = 10_000
#: per (replicate, band) and estimator: the shift of the zero rate at the band midpoint with
#: the estimator unchanged and re-estimated on the retained bonds, the out-of-sample error of
#: the deleted bonds' prices under both (against the observed and against the true prices),
#: the in-sample errors, the decay parameter
STAGE_B_COLUMNS = ("n_b", "shift_bp_fixed", "shift_bp", "lbo_rmse_fixed", "lbo_rmse", "insample_rmse", "tau",
                   "lbo_true_fixed", "lbo_true", "insample_true")


def cells_stage_b():
    """Cell list of stage B: every truth x noise on the full design, smoothing by LOO."""
    return [(truth, noise) for truth in TRUTHS for noise in NOISES]


def _bp_shift(d_full, d_minus, index, t):
    return float((np.log(d_full[index]) - np.log(d_minus[index])) / t * 1e4)


def _rmse(residual):
    return float(np.sqrt(np.mean(residual ** 2)))


def run_estimator_replicate(setup, noise, rng):
    """Stage B: one snapshot of the full design and the three estimators on the same data;
    {estimator: array (band, STAGE_B_COLUMNS)}.

    The Nelson-Siegel curves have no tuning parameter, so their "unchanged" and
    "re-estimated" columns coincide."""
    A, L, knots = setup.A, setup.L, setup.grid.knots
    eps, _ = noise_draw(noise, setup.durations, rng)
    z = A @ setup.d_star + eps
    lam = loocv_lambda_fast(A, z, L, SIM_LAMBDA_GRID)[0]
    _, d_hat = fit(A, z, lam, L)
    fits = {"ns_fixed": fit_ns(A, z, knots, tau=NS_TAU), "ns_free": fit_ns(A, z, knots)}
    out = {name: np.full((len(BANDS), len(STAGE_B_COLUMNS)), np.nan) for name in ESTIMATORS}
    truth = A @ setup.d_star
    insample = {"tikhonov": _rmse(z - A @ d_hat), **{name: _rmse(z - A @ fits[name][0]) for name in fits}}
    insample_true = {"tikhonov": _rmse(truth - A @ d_hat),
                     **{name: _rmse(truth - A @ fits[name][0]) for name in fits}}
    taus = {"tikhonov": np.nan, "ns_fixed": NS_TAU, "ns_free": fits["ns_free"][2]}
    for low in BANDS:
        rows = band_rows(setup.taus, low)
        if len(rows) == 0:
            continue
        keep = np.setdiff1d(np.arange(len(z)), rows)
        t, index = low + 0.5, 2 * low
        _, d_minus = refit(A, z, lam, L, rows)
        lam_new = loocv_lambda_fast(A[keep], z[keep], L, SIM_LAMBDA_GRID)[0]
        _, d_retuned = refit(A, z, lam_new, L, rows)
        reduced = {name: fit_ns(A[keep], z[keep], knots, **({"tau": NS_TAU} if name == "ns_fixed" else {}))
                   for name in fits}
        estimates = {"tikhonov": (d_minus, d_retuned), "ns_fixed": (reduced["ns_fixed"][0],) * 2,
                     "ns_free": (reduced["ns_free"][0],) * 2}
        for name, (d_fixed, d_new) in estimates.items():
            full = d_hat if name == "tikhonov" else fits[name][0]
            out[name][low] = [len(rows), _bp_shift(full, d_fixed, index, t), _bp_shift(full, d_new, index, t),
                              _rmse(z[rows] - A[rows] @ d_fixed), _rmse(z[rows] - A[rows] @ d_new),
                              insample[name], taus[name],
                              _rmse(truth[rows] - A[rows] @ d_fixed), _rmse(truth[rows] - A[rows] @ d_new),
                              insample_true[name]]
    return out
