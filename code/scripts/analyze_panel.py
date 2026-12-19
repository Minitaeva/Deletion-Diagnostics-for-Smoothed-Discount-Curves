"""Hypotheses and headline tables of the market panels (docs/DECISIONS.md, D11, D14-D16).

    python code/scripts/analyze_panel.py                 every market whose panel is on disk
    python code/scripts/analyze_panel.py --market de     one market

Reads data/processed/panel/<market>_bands.csv and <market>_days.csv and writes
<market>_headline.csv (quarterly dates x bands) and <market>_analysis.json: PH1-PH3 with
the cluster bootstrap by date, the leave-one-date-out robustness of their point estimates,
and band and day summaries of the whole daily panel (the path of the smoothing parameter,
the largest shifts).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

from curvedowndate import panelstats as ps  # noqa: E402
from curvedowndate.spectral import LAMBDA_GRID  # noqa: E402

PANEL = ROOT / "data" / "processed" / "panel"
MATRICES = ("shift_D", "plug_q", "F", "noise_sd_bound", "retune_q", "deletion_q", "total_q")
HEADLINE_COLUMNS = ("t_years", "n_removed", "F", "eta", "shift_D", "shift_bp", "plug_q", "noise_sd_bound", "certificate",
                    "bound_ratio", "lam_new", "deletion_q", "retune_q", "total_q")
BAND_SUMMARY = ("n_removed", "F", "eta", "variance_added", "cos", "bound_ratio", "heldout_price_RMSE")
DAY_SUMMARY = ("n_selected", "lam", "sigma_hat", "edf", "train_rmse", "tau_min", "tau_max")
QUANTILES = (0.05, 0.25, 0.5, 0.75, 0.95)
#: Ends of the candidate grid that a daily fit can select: zero is inadmissible because the
#: design has fewer independent rows than knots.
GRID_BOUNDS = (float(LAMBDA_GRID[LAMBDA_GRID > 0].min()), float(LAMBDA_GRID[-1]))
ROBUSTNESS_REPS = 500


def distribution(values) -> dict:
    """Mean, quantiles and extremes of the finite entries; None without entries."""
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    if not len(values):
        return {"n": 0}
    quantiles = np.quantile(values, QUANTILES)
    return {"n": int(len(values)), "mean": float(values.mean()), "min": float(values.min()),
            "q05": float(quantiles[0]), "q25": float(quantiles[1]), "median": float(quantiles[2]),
            "q75": float(quantiles[3]), "q95": float(quantiles[4]), "max": float(values.max())}


def clean(obj):
    """JSON-ready copy: numpy scalars to Python numbers, non-finite numbers to None."""
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return clean(obj.tolist())
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return float(obj) if np.isfinite(obj) else None
    return obj


def headline_table(bands: pd.DataFrame, days: pd.DataFrame, dates) -> tuple[pd.DataFrame, dict]:
    """Band diagnostics of the quarterly dates with the day-level quantities."""
    day = pd.to_datetime(bands["date"]).dt.date
    table = bands[day.isin(dates)].copy()
    table = table[table["n_removed"] > 0]
    day_info = days.assign(_date=pd.to_datetime(days["date"]).dt.date).set_index("_date")
    for name in ("m", "lam", "sigma_hat", "edf"):
        table[name] = pd.to_datetime(table["date"]).dt.date.map(day_info[name])
    table = table.sort_values(["date", "band"]).reset_index(drop=True)
    front = ["date", "band"] + [c for c in HEADLINE_COLUMNS if c in table]
    table = table[front + ["m", "lam", "sigma_hat", "edf"]]
    wide = {"F": table.pivot(index="date", columns="band", values="F"),
            "shift_bp": table.pivot(index="date", columns="band", values="shift_bp"),
            "n_removed": table.pivot(index="date", columns="band", values="n_removed")}
    return table, wide


def band_descriptives(bands: pd.DataFrame) -> dict:
    """Per band over the whole daily panel."""
    out = {}
    for band, frame in bands[bands["n_removed"] > 0].groupby("band"):
        entry = {name: distribution(frame[name]) for name in BAND_SUMMARY}
        entry["shift_bp_abs"] = distribution(frame["shift_bp"].abs())
        entry["share_F_above_1p1"] = float((frame["F"] > 1.1).mean())
        entry["share_F_above_1p2"] = float((frame["F"] > 1.2).mean())
        entry["share_lambda_unchanged"] = float((frame["lam_new"] == frame["lam"]).mean())
        out[str(int(band))] = entry
    return out


def leave_one_date_out(matrices, factor, reps: int = ROBUSTNESS_REPS) -> dict:
    """Point estimates of PH1-PH3 with one headline date removed at a time: [min, max]."""
    out = {"difference_rho": [], "coverage": [], "share_bands_median_retune_below": [],
           "share_bands_q95_total_above": []}
    count = matrices["shift_D"].shape[0]
    for k in range(count):
        keep = np.arange(count) != k
        sub = {name: values[keep] for name, values in matrices.items()}
        first = ps.ph1(sub["shift_D"], sub["plug_q"], factor[keep], reps)["inside_dates"]["difference"]["estimate"]
        second = ps.ph2(sub["shift_D"], sub["plug_q"], sub["noise_sd_bound"], reps)
        third = ps.ph3(sub["retune_q"], sub["deletion_q"], sub["total_q"], reps)
        out["difference_rho"].append(first)
        out["coverage"].append(second["coverage"]["estimate"])
        out["share_bands_median_retune_below"].append(third["share_bands_median_retune_below"]["estimate"])
        out["share_bands_q95_total_above"].append(third["share_bands_q95_total_above"]["estimate"])
    return {name: [float(min(values)), float(max(values))] for name, values in out.items()}


def day_descriptives(days: pd.DataFrame) -> dict:
    """Day-level quantities over the whole panel and by year."""
    used = days[days["m"].fillna(0) > 0].copy()
    used["year"] = pd.to_datetime(used["date"]).dt.year
    out = {name: distribution(used[name]) for name in DAY_SUMMARY}
    out["share_lambda_at_grid_bounds"] = float(used["lam"].isin(GRID_BOUNDS).mean())
    out["lambda_grid_bounds"] = list(GRID_BOUNDS)
    by_year = {}
    for year, frame in used.groupby("year"):
        by_year[str(year)] = {
            "days": int(len(frame)),
            **{name: distribution(frame[name]) for name in ("n_selected", "lam", "sigma_hat", "edf")},
            "share_lambda_at_grid_bounds": float(frame["lam"].isin(GRID_BOUNDS).mean()),
        }
    out["by_year"] = by_year
    return out


def largest_shifts(bands: pd.DataFrame, count: int = 20) -> list[dict]:
    """The band-days with the largest shift of the zero rate at the band midpoint."""
    frame = bands[bands["n_removed"] > 0].copy()
    frame["abs_shift_bp"] = frame["shift_bp"].abs()
    columns = ("date", "band", "n_removed", "F", "eta", "shift_D", "shift_bp", "plug_q", "bound_ratio", "lam_new")
    return clean(frame.sort_values("abs_shift_bp", ascending=False).head(count)[list(columns)].to_dict("records"))


def market_report(market: str) -> dict:
    bands = pd.read_csv(PANEL / f"{market}_bands.csv")
    days = pd.read_csv(PANEL / f"{market}_days.csv")
    dates = ps.headline_dates(days)
    headline, wide = headline_table(bands, days, dates)
    headline.to_csv(PANEL / f"{market}_headline.csv", index=False, float_format="%.10g")
    _, matrices = ps.band_matrices(bands, dates, MATRICES)
    factor = np.sqrt(np.maximum(matrices["F"] ** 2 - 1.0, 0.0))
    factor[~np.isfinite(matrices["F"])] = np.nan
    return {
        "market": market,
        "headline_dates": [str(d) for d in dates],
        "headline": {
            "days_with_cross_section": int(len(dates)),
            "n_removed": {str(int(b)): distribution(column) for b, column in wide["n_removed"].items()},
            "F": {str(int(b)): distribution(column) for b, column in wide["F"].items()},
            "shift_bp_abs": {str(int(b)): distribution(column.abs()) for b, column in wide["shift_bp"].items()},
            "lam": distribution(headline["lam"]), "sigma_hat": distribution(headline["sigma_hat"]),
            "m": distribution(headline["m"]),
            "share_lambda_unchanged": float((headline["lam_new"] == headline["lam"]).mean()),
        },
        "PH1": ps.ph1(matrices["shift_D"], matrices["plug_q"], factor),
        "PH2": ps.ph2(matrices["shift_D"], matrices["plug_q"], matrices["noise_sd_bound"]),
        "PH3": ps.ph3(matrices["retune_q"], matrices["deletion_q"], matrices["total_q"]),
        "robustness_not_preregistered": {
            "note": "Added after the panel had been looked at; point estimates only.",
            "headline_dates_at_grid_bound": headline.loc[headline["lam"].isin(GRID_BOUNDS), "date"].unique().tolist(),
            "leave_one_date_out": leave_one_date_out(matrices, factor),
        },
        "exploratory_not_preregistered": {
            "note": "Added after the panel had been looked at; descriptive only.",
            "noise_dominance": ps.noise_dominance(matrices["shift_D"], matrices["plug_q"], matrices["noise_sd_bound"]),
            "rho_shift_with_noise_scale_inside_dates": ps.rank_correlations(
                matrices["shift_D"], matrices["noise_sd_bound"], factor, "date")["rho_plug"],
        },
        "descriptives": {"bands": band_descriptives(bands), "days": day_descriptives(days),
                         "largest_shifts": largest_shifts(bands)},
    }


def fmt(interval: dict) -> str:
    return f"{interval['estimate']:.3f} [{interval['lower']:.3f}; {interval['upper']:.3f}]"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--market", default=None, help="de or nl; default: every panel on disk")
    opts = parser.parse_args()
    markets = [opts.market] if opts.market else sorted({p.name.split("_")[0] for p in PANEL.glob("*_bands.csv")})
    for market in markets:
        report = market_report(market)
        (PANEL / f"{market}_analysis.json").write_text(json.dumps(clean(report), indent=1), encoding="utf-8")
        inside = report["PH1"]["inside_dates"]
        print(f"{market}: {len(report['headline_dates'])} headline dates, "
              f"{report['headline_dates'][0]} … {report['headline_dates'][-1]}")
        print(f"  PH1 rho |plug| {fmt(inside['rho_plug'])}, rho factor {fmt(inside['rho_factor'])}, "
              f"difference {fmt(inside['difference'])}, supported {report['PH1']['supported']}")
        print(f"  PH2 coverage {fmt(report['PH2']['coverage'])} of {report['PH2']['band_days']} band-days "
              f"(without the plug-in term {fmt(report['PH2']['coverage_without_plug_in'])}), "
              f"supported {report['PH2']['supported']}")
        noise = report["exploratory_not_preregistered"]["noise_dominance"]
        print(f"  noise dominance: |plug|/noise sd quantiles {noise['plug_over_noise_sd_quantiles']}, "
              f"|shift|/noise sd quantiles {noise['shift_over_noise_sd_quantiles']}, sign agreement "
              f"{fmt(noise['sign_agreement'])}")
        print(f"  PH3 bands with median |retune|/|deletion| < {ps.RETUNE_MEDIAN_LIMIT}: "
              f"{fmt(report['PH3']['share_bands_median_retune_below'])}; bands with q95 |total|/|deletion| > "
              f"{ps.TOTAL_Q95_LIMIT}: {fmt(report['PH3']['share_bands_q95_total_above'])}; "
              f"supported {report['PH3']['supported']}")


if __name__ == "__main__":
    main()
