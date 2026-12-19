"""Tests of the panel statistics: headline dates, band matrices, the cluster bootstrap and
the three panel hypotheses of docs/DECISIONS.md (D15, D16)."""
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose
from scipy.stats import spearmanr

from curvedowndate import panelstats as ps


def band_table(rows) -> pd.DataFrame:
    """Band table with the columns the statistics read."""
    return pd.DataFrame(rows, columns=["date", "band", "n_removed", "shift_D", "plug_q", "F", "noise_sd_bound",
                                       "retune_q", "deletion_q", "total_q"])


def test_headline_dates_follow_the_rule_and_skip_days_without_cross_section():
    dates = pd.bdate_range("2021-01-04", "2026-10-30")
    days = pd.DataFrame({"date": dates, "m": np.ones(len(dates))})
    holidays = days["date"].isin([pd.Timestamp("2024-03-15"), pd.Timestamp("2024-03-18")])   # Good Friday, Easter Monday
    days.loc[holidays, "m"] = np.nan
    dates = ps.headline_dates(days)
    assert len(dates) == 24 and dates[0] == date(2021, 3, 15) and dates[-1] == date(2026, 10, 15)
    assert date(2024, 3, 19) in dates and date(2024, 3, 18) not in dates
    assert dates == sorted(dates) and all(d.month in ps.QUARTER_MONTHS or d == ps.LAST_HEADLINE for d in dates)
    assert all(d >= date(d.year, d.month, 15) for d in dates)


def test_headline_dates_on_a_short_panel():
    days = pd.DataFrame({"date": ["2024-12-31", "2025-01-02", "2025-01-15", "2025-03-14", "2025-03-17"], "m": [1, 1, 1, 1, 1]})
    assert ps.headline_dates(days) == [date(2024, 12, 31), date(2025, 3, 17)]


def test_band_matrices_place_the_entries_and_leave_the_rest_missing():
    bands = band_table([
        ("2025-01-02", 0, 3, 0.5, 0.1, 1.2, 0.3, 0.0, 0.5, 0.5),
        ("2025-01-02", 1, 0, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan),
        ("2025-01-03", 0, 2, 0.7, -0.2, 1.1, 0.4, 0.1, 0.7, 0.8),
        ("2025-01-03", 1, 1, 0.2, 0.0, 3.0, 1.0, 0.0, 0.2, 0.2),
        ("2025-01-06", 0, 4, 0.1, 0.0, 1.0, 0.2, 0.0, 0.1, 0.1),
    ])
    values, matrices = ps.band_matrices(bands, [date(2025, 1, 2), date(2025, 1, 3)], ["shift_D", "F"])
    assert values == [0.0, 1.0]
    assert_allclose(matrices["shift_D"], [[0.5, np.nan], [0.7, 0.2]])
    assert matrices["F"][1].tolist() == [1.1, 3.0] and np.isnan(matrices["F"][0, 1])


def test_cluster_bootstrap_is_reproducible_and_brackets_the_estimate():
    rng = np.random.default_rng(1)
    values = rng.normal(size=60)
    first = ps.cluster_bootstrap(lambda idx: float(np.mean(values[idx])), 60, reps=1000, seed=3)
    second = ps.cluster_bootstrap(lambda idx: float(np.mean(values[idx])), 60, reps=1000, seed=3)
    other = ps.cluster_bootstrap(lambda idx: float(np.mean(values[idx])), 60, reps=1000, seed=4)
    assert first == second and first != other
    assert first["lower"] < first["estimate"] < first["upper"]
    assert first["estimate"] == pytest.approx(values.mean())
    constant = ps.cluster_bootstrap(lambda idx: 1.0, 10, reps=200, seed=3)
    assert constant == {"estimate": 1.0, "lower": 1.0, "upper": 1.0}


def test_spearman_matches_scipy_and_handles_missing_and_constant_columns():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(30, 4))
    y = rng.normal(size=(30, 4))
    y[:, 1] = x[:, 1] * 2 + 0.1 * rng.normal(size=30)          # strong positive rank correlation
    y[:, 2] = 5.0                                              # constant column
    x[0:28, 3] = np.nan                                        # too few pairs
    x[:5, 1] = np.nan
    out = ps.spearman_columns(x, y)
    assert out[0] == pytest.approx(spearmanr(x[:, 0], y[:, 0]).statistic, abs=1e-14)
    ok = np.isfinite(x[:, 1])
    assert out[1] == pytest.approx(spearmanr(x[ok, 1], y[ok, 1]).statistic, abs=1e-14) and out[1] > 0.9
    assert np.isnan(out[2]) and np.isnan(out[3])
    # average ranks for ties, as in scipy
    tied = np.repeat(np.arange(10.0), 3)[:, None]
    noisy = (np.arange(30.0) + rng.integers(0, 2, 30))[:, None]
    assert ps.spearman_columns(tied, noisy)[0] == pytest.approx(spearmanr(tied[:, 0], noisy[:, 0]).statistic, abs=1e-14)


def grid(n_dates, n_bands, seed):
    rng = np.random.default_rng(seed)
    shape = (n_dates, n_bands)
    noise = 0.02 * np.ones(shape)
    shift = rng.normal(size=shape) * noise
    factor = rng.uniform(0.05, 0.3, size=shape)
    return shift, shift.copy(), factor, noise                  # a perfect predictor of the shift


def test_ph1_detects_a_better_predictor_and_rejects_a_worse_one():
    shift, plug, factor, _ = grid(30, 6, 5)
    result = ps.ph1(shift, plug, factor, reps=500, seed=1)
    inside = result["inside_dates"]
    assert inside["clusters"] == 30 and result["supported"]
    assert inside["difference"]["estimate"] > 0.5 and inside["difference"]["lower"] > 0
    assert inside["rho_plug"]["estimate"] > 0.8
    worse = ps.ph1(shift, -plug, factor, reps=500, seed=1)      # |.| of the sign-flipped predictor is the same
    assert worse["inside_dates"]["difference"]["estimate"] == pytest.approx(inside["difference"]["estimate"])
    partial = plug.copy()                                        # blind in two of six bands
    partial[:, 4:] = 0.0
    assert 0.2 < ps.ph1(shift, partial, factor, reps=500, seed=1)["inside_dates"]["difference"]["estimate"] < 0.8
    random_plug = ps.ph1(shift, plug * 0 + np.random.default_rng(9).normal(size=plug.shape), factor, reps=500, seed=1)
    assert abs(random_plug["inside_dates"]["difference"]["estimate"]) < 0.2
    # the missing bands of a date are left out of the correlations
    sparse = shift.copy()
    sparse[:10, 1:] = np.nan
    sparse_plug, sparse_factor = plug.copy(), factor.copy()
    sparse_plug[:10, 1:], sparse_factor[:10, 1:] = np.nan, np.nan
    result_sparse = ps.ph1(sparse, sparse_plug, sparse_factor, reps=200, seed=1)
    assert np.isfinite(result_sparse["inside_dates"]["difference"]["estimate"])


def test_ph2_counts_the_covered_band_days_with_the_cluster_interval():
    n_dates, n_bands = 24, 5
    shift = np.zeros((n_dates, n_bands))
    plug = np.zeros((n_dates, n_bands))
    noise = np.ones((n_dates, n_bands))
    shift[0, :] = 2.5                                             # one date not covered
    shift[1, 0] = np.nan                                          # missing band-day
    result = ps.ph2(shift, plug, noise, reps=400, seed=1)
    assert result["band_days"] == n_dates * n_bands - 1
    assert result["coverage"]["estimate"] == pytest.approx(1 - n_bands / (n_dates * n_bands - 1))
    # a resample draws the uncovered date about once; its 2.5% quantile lies between three and four copies
    assert 114 / 134 < result["coverage"]["lower"] < 114 / 129 and result["coverage"]["upper"] == pytest.approx(1.0)
    assert result["supported"] is False
    assert result["coverage_by_band"][0] == pytest.approx(22 / 23) and result["coverage_by_band"][1] == pytest.approx(23 / 24)
    assert result["coverage_without_plug_in"]["estimate"] == result["coverage"]["estimate"]
    # the plug-in term is what covers a shift beyond the noise bound
    shift[2, 2] = 3.0
    assert ps.ph2(shift, plug, noise, reps=100, seed=1)["coverage"]["estimate"] < result["coverage"]["estimate"]
    plug[2, 2] = -3.0
    again = ps.ph2(shift, plug, noise, reps=100, seed=1)
    assert again["coverage"]["estimate"] == pytest.approx(result["coverage"]["estimate"])
    assert again["coverage_without_plug_in"]["estimate"] < result["coverage"]["estimate"]


def test_ph3_shares_of_bands_and_the_decision():
    n_dates = 30
    deletion = np.ones((n_dates, 4))
    retune = np.zeros((n_dates, 4))
    total = np.ones((n_dates, 4))
    retune[:, 3] = 0.5                                            # one band with large retuning
    total[:, 3] = 1.0 + 0.5 * np.sin(np.arange(n_dates))          # q95 above one in this band
    total[:, 2] = 0.5                                             # q95 below one in this band
    result = ps.ph3(retune, deletion, total, reps=300, seed=1)
    assert result["share_bands_median_retune_below"]["estimate"] == pytest.approx(0.75)
    assert result["share_bands_median_retune_below"]["lower"] == pytest.approx(0.75)
    assert result["share_bands_q95_total_above"]["estimate"] == pytest.approx(0.25)
    assert result["supported"] is False
    assert [b["median_abs_retune_over_deletion"] for b in result["by_band"]] == [0, 0, 0, 0.5]
    assert result["by_band"][2]["q95_abs_total_over_deletion"] == pytest.approx(0.5)


def test_noise_dominance_reports_scales_and_signs():
    shift = np.array([[1.0, -2.0, np.nan], [0.5, 3.0, 0.0]])
    plug = np.array([[0.5, -0.25, 0.1], [-0.5, 1.0, 0.0]])
    noise = np.array([[1.0, 1.0, 1.0], [1.0, 2.0, 1.0]])
    result = ps.noise_dominance(shift, plug, noise, reps=200, seed=1)
    assert result["sign_agreement"]["estimate"] == pytest.approx(0.8)
    assert result["plug_over_noise_sd_quantiles"] == pytest.approx([0.05, 0.25, 0.5, 0.5, 0.5])
    assert result["shift_over_noise_sd_quantiles"] == pytest.approx([0.1, 0.5, 1.0, 1.5, 1.9])
    assert result["band_days_where_plug_at_least_half_noise"] == 3
    # three of the five valid band-days have |plug| >= half the noise scale; the signs agree in two of them
    large = result["share_plug_at_least_half_noise"]
    assert large["estimate"] == pytest.approx(0.6) and large["lower"] <= 0.6 <= large["upper"]
    conditional = result["sign_agreement_where_plug_at_least_half_noise"]
    assert conditional["estimate"] == pytest.approx(2 / 3)
    assert conditional["lower"] <= 2 / 3 <= conditional["upper"]
