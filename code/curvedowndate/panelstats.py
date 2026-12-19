"""Statistics of the daily panel under the protocol of docs/DECISIONS.md (D11, D15, D16).

The quarterly headline dates, the cluster bootstrap by date and the panel hypotheses
PH1-PH3 are computed from the band table of one market (one row per quote day and band).
The bands of one date are dependent, so every interval resamples dates; the rank
correlations inside a date (between bands) and inside a band (between dates) are
reported separately.
"""
import warnings
from datetime import date

import numpy as np
from dateutil.relativedelta import relativedelta
import pandas as pd
from scipy.stats import spearmanr

QUARTER_MONTHS = (3, 6, 9, 12)
HEADLINE_DAY = 15
LAST_HEADLINE = date(2026, 10, 15)
BOOTSTRAP_REPS = 5000
BOOTSTRAP_SEED = 20261205
Z = 1.96
RETUNE_MEDIAN_LIMIT = 0.25
TOTAL_Q95_LIMIT = 1.0
MIN_PAIRS = 3
QUANTILES = (0.05, 0.25, 0.5, 0.75, 0.95)


def headline_dates(days: pd.DataFrame) -> list[date]:
    """Quarterly headline dates: the first quoted day with a cross-section on or after the
    15th of March, June, September and December; the fourth quarter of 2026 is represented
    by 15 October 2026."""
    quoted = sorted(pd.to_datetime(days.loc[days["m"].fillna(0) > 0, "date"]).dt.date)
    targets = [date(year, month, HEADLINE_DAY) for year in sorted({d.year for d in quoted}) for month in QUARTER_MONTHS]
    targets = [target for target in targets if target < LAST_HEADLINE] + [LAST_HEADLINE]
    out = []
    for target in targets:
        later = [d for d in quoted if target <= d < target + relativedelta(months=3)]
        if later and (not out or out[-1] != later[0]):
            out.append(later[0])
    return out


def band_matrices(bands: pd.DataFrame, dates, columns) -> tuple[list, dict]:
    """(band lower ends, {column: array dates x bands}) of the band table on the given
    dates; entries without a removed bond are missing."""
    day = pd.to_datetime(bands["date"]).dt.date
    table = bands[day.isin(dates).to_numpy() & (bands["n_removed"] > 0).to_numpy()]
    band_values = sorted(float(b) for b in bands["band"].unique())
    at_date = {d: i for i, d in enumerate(dates)}
    at_band = {b: j for j, b in enumerate(band_values)}
    rows = np.array([at_date[d] for d in pd.to_datetime(table["date"]).dt.date], int)
    cols = np.array([at_band[float(b)] for b in table["band"]], int)
    out = {}
    for name in columns:
        values = np.full((len(dates), len(band_values)), np.nan)
        values[rows, cols] = table[name].to_numpy(float)
        out[name] = values
    return band_values, out


def cluster_bootstrap(statistic, n_dates: int, reps: int = BOOTSTRAP_REPS, seed: int = BOOTSTRAP_SEED,
                      conditional: bool = False) -> dict:
    """Estimate and percentile 95% interval of statistic(date indices) under resampling
    of the dates with replacement.  A conditional statistic (undefined when a resample
    contains no qualifying observation) is bootstrapped over the resamples where it exists."""
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_dates, size=(reps, n_dates))
    everything = np.arange(n_dates)
    out = np.array([statistic(everything[draw]) for draw in draws])
    lower, upper = (np.nanpercentile if conditional else np.percentile)(out, [2.5, 97.5])
    return {"estimate": float(statistic(everything)), "lower": float(lower), "upper": float(upper)}


def spearman_columns(x, y) -> np.ndarray:
    """Spearman correlation of two arrays of the same shape, column by column, the ranks
    taken over the finite pairs; missing where a column has too few pairs or one of the
    variables is constant."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    rx = pd.DataFrame(np.where(ok, x, np.nan)).rank().to_numpy()
    ry = pd.DataFrame(np.where(ok, y, np.nan)).rank().to_numpy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        dx, dy = rx - np.nanmean(rx, axis=0), ry - np.nanmean(ry, axis=0)
        sx = np.sqrt(np.nanmean(dx * dx, axis=0))
        sy = np.sqrt(np.nanmean(dy * dy, axis=0))
        out = np.nanmean(np.where(ok, dx * dy, np.nan), axis=0) / (sx * sy)
    out[(ok.sum(axis=0) < MIN_PAIRS) | ~np.isfinite(out) | (sx == 0) | (sy == 0)] = np.nan
    return out


def _mean(values) -> float:
    values = np.asarray(values, float)
    ok = np.isfinite(values)
    return float(np.mean(values[ok])) if ok.any() else np.nan


def _per_band(matrix, idx, statistic) -> np.ndarray:
    """`statistic` of the finite entries of every band column on the resampled dates."""
    out = np.full(matrix.shape[1], np.nan)
    for j in range(matrix.shape[1]):
        values = matrix[idx, j]
        values = values[np.isfinite(values)]
        if len(values):
            out[j] = statistic(values)
    return out


def rank_correlations(shift, plug, factor, by: str, reps: int = BOOTSTRAP_REPS,
                     seed: int = BOOTSTRAP_SEED) -> dict:
    """Mean Spearman correlation of |shift| with |plug| and with the information-loss
    factor sqrt(F^2 - 1), with the cluster bootstrap by date.  `by` is "date" (across the
    bands of each date) or "band" (across the dates of each band); the dates are the
    resampled clusters in both cases."""
    n_dates = shift.shape[0]
    everything = np.arange(n_dates)
    size = np.abs(np.asarray(shift, float))
    if by == "date":
        rho_plug = spearman_columns(size.T, np.abs(plug).T)
        rho_factor = spearman_columns(size.T, factor.T)
    else:
        def correlations(idx):
            return spearman_columns(size[idx], np.abs(plug[idx])), spearman_columns(size[idx], factor[idx])
        rho_plug, rho_factor = correlations(everything)
    both = np.isfinite(rho_plug) & np.isfinite(rho_factor)

    def masked(idx):
        if by == "date":
            return np.where(both, rho_plug, np.nan)[idx], np.where(both, rho_factor, np.nan)[idx]
        plug_rho, factor_rho = correlations(idx)
        ok = np.isfinite(plug_rho) & np.isfinite(factor_rho)
        return np.where(ok, plug_rho, np.nan), np.where(ok, factor_rho, np.nan)

    return {
        "clusters": int(both.sum()),
        "rho_plug": cluster_bootstrap(lambda idx: _mean(masked(idx)[0]), n_dates, reps, seed),
        "rho_factor": cluster_bootstrap(lambda idx: _mean(masked(idx)[1]), n_dates, reps, seed),
        "difference": cluster_bootstrap(lambda idx: _mean(masked(idx)[0] - masked(idx)[1]), n_dates, reps, seed),
    }


def ph1(shift, plug, factor, reps: int = BOOTSTRAP_REPS, seed: int = BOOTSTRAP_SEED) -> dict:
    """PH1: inside the dates the plug-in predictor ranks |shift| better than sqrt(F^2 - 1)."""
    inside_dates = rank_correlations(shift, plug, factor, "date", reps, seed)
    return {
        "inside_dates": inside_dates,
        "inside_bands": rank_correlations(shift, plug, factor, "band", reps, seed),
        "supported": bool(inside_dates["difference"]["lower"] > 0),
    }


def ph2(shift, plug, noise, reps: int = BOOTSTRAP_REPS, seed: int = BOOTSTRAP_SEED) -> dict:
    """PH2: |shift| <= |plug| + z sigma sqrt(v (F^2 - 1)) in at least 95% of the band-days."""
    shift, plug, noise = (np.asarray(x, float) for x in (shift, plug, noise))
    valid = np.isfinite(shift) & np.isfinite(plug) & np.isfinite(noise)
    with_plug = valid & (np.abs(shift) <= np.abs(plug) + Z * noise)
    without = valid & (np.abs(shift) <= Z * noise)

    def share(covered):
        return cluster_bootstrap(lambda idx: float(covered[idx].sum() / valid[idx].sum()), shift.shape[0], reps, seed)

    result = {"band_days": int(valid.sum()), "coverage": share(with_plug), "coverage_without_plug_in": share(without)}
    result["supported"] = bool(result["coverage"]["lower"] >= 0.95)
    counts = valid.sum(axis=0)
    result["coverage_by_band"] = [float(with_plug[:, j].sum() / counts[j]) if counts[j] else None for j in range(shift.shape[1])]
    return result


def ph3(retune, deletion, total, reps: int = BOOTSTRAP_REPS, seed: int = BOOTSTRAP_SEED) -> dict:
    """PH3: the median of |retuning| / |deletion| stays below RETUNE_MEDIAN_LIMIT in at
    least three quarters of the bands, and the 95% quantile of |total| / |deletion| exceeds
    TOTAL_Q95_LIMIT in at least half of the bands."""
    retune, deletion, total = (np.asarray(x, float) for x in (retune, deletion, total))
    ratio_retune = np.abs(retune) / np.abs(deletion)
    ratio_total = np.abs(total) / np.abs(deletion)
    n_dates = retune.shape[0]

    def share(ratio, statistic, limit, below):
        def value(idx):
            per_band = _per_band(ratio, idx, statistic)
            ok = np.isfinite(per_band)
            if not ok.any():
                return np.nan
            return float(np.mean(per_band[ok] < limit) if below else np.mean(per_band[ok] > limit))
        return cluster_bootstrap(value, n_dates, reps, seed)

    everything = np.arange(n_dates)
    medians = _per_band(ratio_retune, everything, np.median)
    quantiles = _per_band(ratio_total, everything, lambda x: np.percentile(x, 95))
    result = {
        "bands": int(np.isfinite(medians).sum()),
        "share_bands_median_retune_below": share(ratio_retune, np.median, RETUNE_MEDIAN_LIMIT, True),
        "share_bands_q95_total_above": share(ratio_total, lambda x: np.percentile(x, 95), TOTAL_Q95_LIMIT, False),
    }
    result["supported"] = bool(result["share_bands_median_retune_below"]["lower"] >= 0.75
                               and result["share_bands_q95_total_above"]["lower"] >= 0.5)
    result["by_band"] = [
        {"median_abs_retune_over_deletion": None if not np.isfinite(m) else float(m),
         "q95_abs_total_over_deletion": None if not np.isfinite(t) else float(t)}
        for m, t in zip(medians, quantiles)
    ]
    return result


def noise_dominance(shift, plug, noise, reps: int = BOOTSTRAP_REPS, seed: int = BOOTSTRAP_SEED) -> dict:
    """Descriptive: the plug-in prediction and the shift in units of the noise scale, and
    the agreement of the signs of the prediction and of the shift."""
    shift, plug, noise = (np.asarray(x, float) for x in (shift, plug, noise))
    valid = np.isfinite(shift) & np.isfinite(plug) & np.isfinite(noise) & (noise > 0)
    plug_ratio = np.where(valid, np.abs(plug) / noise, np.nan)
    shift_ratio = np.where(valid, np.abs(shift) / noise, np.nan)
    agree = np.where(valid, np.sign(plug) == np.sign(shift), np.nan)
    large = valid & (plug_ratio >= 0.5)

    def share(mask, within=None):
        """Mean of a 0-1 flag over the valid band-days (over those inside `within` if given)."""
        def value(idx):
            picked = mask[idx][valid[idx] & (True if within is None else within[idx])]
            return float(np.mean(picked)) if len(picked) else np.nan
        return cluster_bootstrap(value, shift.shape[0], reps, seed, conditional=within is not None)

    def quantiles(values):
        values = values[np.isfinite(values)]
        return [float(x) for x in np.quantile(values, QUANTILES)] if len(values) else None

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        small = float(np.nanmean(np.where(valid, plug_ratio < 0.25, np.nan)))
    return {
        "plug_over_noise_sd_quantiles": quantiles(plug_ratio),
        "shift_over_noise_sd_quantiles": quantiles(shift_ratio),
        "share_plug_below_quarter_noise_sd": small,
        "sign_agreement": share(agree),
        "share_plug_at_least_half_noise": share(large.astype(float)),
        "sign_agreement_where_plug_at_least_half_noise": share(agree, large),
        "band_days_where_plug_at_least_half_noise": int(large.sum()),
    }
