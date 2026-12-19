#!/usr/bin/env python3
"""Empirical leads on the October-2026 snapshot, recomputed with the package.

    python code/scripts/legacy_analysis.py

Writes data/processed/legacy_oct2026/legacy_analysis.json and prints a summary.
The noise level uses the effective degrees of freedom: sigma^2 = RSS / (m - tr(G)).
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

from curvedowndate.deletion import band_rows, diagnose, retuned_shift, shift_decomposition  # noqa: E402
from curvedowndate.estimators import (  # noqa: E402
    LAMBDA_GRID, fit, loocv_curve, loocv_lambda, solve_spd,
)
from curvedowndate.grid import DEFAULT_GRID  # noqa: E402
from curvedowndate.legacy import QUOTES, load_snapshot  # noqa: E402


def analyse():
    snap = load_snapshot()
    knots = DEFAULT_GRID.knots
    scenarios, per_date = [], {}
    for day in QUOTES:
        cs = snap[day]
        lam, cv = loocv_lambda(cs.A, cs.target, cs.L)
        H, d_hat = fit(cs.A, cs.target, lam, cs.L)
        e = cs.target - cs.A @ d_hat
        edf = float(np.einsum("ij,ji->i", cs.A, solve_spd(H, cs.A.T)).sum())
        sigma = float(np.sqrt(e @ e / (cs.m - edf)))
        short = cs.maturity_years < 5
        curve = loocv_curve(cs.A, cs.target, cs.L, LAMBDA_GRID)
        ok = np.isfinite(curve)
        grid, cvv = LAMBDA_GRID[ok], curve[ok]
        flat = {}
        for factor in (4, 16):
            near = (grid >= lam / factor) & (grid <= lam * factor)
            flat[f"cv_range_within_x{factor}"] = float(cvv[near].max() / cvv[near].min())
        per_date[day] = dict(
            lam=lam, loocv=cv, sigma_hat=sigma, edf=edf,
            rmse_all=float(np.sqrt(np.mean(e ** 2))),
            rmse_lt5y=float(np.sqrt(np.mean(e[short] ** 2))),
            rmse_ge5y=float(np.sqrt(np.mean(e[~short] ** 2))),
            **flat,
        )
        for low in range(10):
            rows = band_rows(cs.maturity_years, low)
            if not len(rows):
                continue
            t = low + 0.5
            q = DEFAULT_GRID.node(t)
            d = diagnose(cs.A, cs.target, cs.L, lam, rows, q, base=(H, d_hat))
            plug = shift_decomposition(cs.A, cs.L, d)
            noise_var = float(sigma ** 2 * (q @ plug.noise_cov_operator @ q))
            dy = (np.log(d.d_hat) - np.log(d.d_minus)) / knots * 1e4
            keep = np.setdiff1d(np.arange(cs.m), rows)
            lam_new, cv_new = loocv_lambda(cs.A[keep], cs.target[keep], cs.L)
            rs = retuned_shift(cs.A, cs.target, cs.L, lam, lam_new, rows)
            scenarios.append(dict(
                date=day, band=low, n=d.b, F=d.F, eta=d.eta,
                shift=abs(d.shift_q), bias=abs(float(q @ plug.predicted)),
                noise_sd=float(np.sqrt(noise_var)), cos=float(d.cos),
                z=abs(d.shift_q) / np.sqrt(noise_var),
                bp_node=float(abs(dy[2 * low])), bp_max=float(np.abs(dy).max()),
                t_at_max=float(knots[np.abs(dy).argmax()]),
                heldout=d.heldout_pricing_error,
                lam_ratio=lam_new / lam, cv_ratio=cv_new / cv,
                total_over_deletion=abs(float(q @ rs.total)) / abs(float(q @ rs.deletion_effect)),
                retuning_over_deletion=abs(float(q @ rs.retuning_effect)) / abs(float(q @ rs.deletion_effect)),
            ))

    def corr(key):
        return dict(
            spearman=float(spearmanr([s["F"] for s in scenarios], [s[key] for s in scenarios]).statistic),
            pearson=float(np.corrcoef([s["F"] for s in scenarios], [s[key] for s in scenarios])[0, 1]),
        )

    shifts = np.array([s["shift"] for s in scenarios])
    bias = np.array([s["bias"] for s in scenarios])
    summary = {
        "n_scenarios": len(scenarios),
        "rho_bias_vs_shift": dict(spearman=float(spearmanr(bias, shifts).statistic),
                                  pearson=float(np.corrcoef(bias, shifts)[0, 1])),
        "rho_n_vs_F": float(spearmanr([s["n"] for s in scenarios], [s["F"] for s in scenarios]).statistic),
        "F_vs_shift": corr("shift"),
        "F_vs_noise_sd": corr("noise_sd"),
        "F_vs_bias": corr("bias"),
        "F_vs_heldout": corr("heldout"),
        "lam_ratio_range": [float(min(s["lam_ratio"] for s in scenarios)), float(max(s["lam_ratio"] for s in scenarios))],
        "cv_ratio_range": [float(min(s["cv_ratio"] for s in scenarios)), float(max(s["cv_ratio"] for s in scenarios))],
        "total_over_deletion_range": [float(min(s["total_over_deletion"] for s in scenarios)),
                                      float(max(s["total_over_deletion"] for s in scenarios))],
        "z_max": float(max(s["z"] for s in scenarios)),
        "z_sum_squares": float(sum(s["z"] ** 2 for s in scenarios)),
        "bp_max_all": float(max(s["bp_max"] for s in scenarios)),
        "bp_node_short_band": {day: next(s["bp_node"] for s in scenarios if s["date"] == day and s["band"] == 0) for day in QUOTES},
        "bp_node_excluding_short_band_max": float(max(s["bp_node"] for s in scenarios if s["band"] != 0)),
    }

    # same knot for both bands: is the 7-8 versus 8-9 contrast a coupon effect or locality?
    cs = snap["2026-10-19"]
    lam = per_date["2026-10-19"]["lam"]
    H, d_hat = fit(cs.A, cs.target, lam, cs.L)
    fixed_knot = {
        f"delete_{low}-{low + 1}_at_{t}": diagnose(
            cs.A, cs.target, cs.L, lam, band_rows(cs.maturity_years, low), DEFAULT_GRID.node(t), base=(H, d_hat)
        ).F
        for low in (7, 8) for t in (7.5, 8.5)
    }
    return per_date, scenarios, summary, fixed_knot


def main():
    per_date, scenarios, summary, fixed_knot = analyse()
    out = ROOT / "data" / "processed" / "legacy_oct2026" / "legacy_analysis.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(per_date=per_date, scenarios=scenarios, summary=summary,
                                   fixed_knot=fixed_knot), indent=1), encoding="utf-8")
    print("per date")
    for day, s in per_date.items():
        print(f"  {day}: lam={s['lam']:.1f} cv={s['loocv']:.4f} sigma={s['sigma_hat']:.4f} edf={s['edf']:.1f} "
              f"rmse<5y={s['rmse_lt5y']:.4f} rmse>=5y={s['rmse_ge5y']:.4f} "
              f"cv range x4={s['cv_range_within_x4']:.3f} x16={s['cv_range_within_x16']:.3f}")
    print("scenarios: date band n F |shift| |bias| noise_sd cos bp_node bp_max lam_ratio total/ deletion")
    for s in scenarios:
        print(f"  {s['date']} {s['band']:2d} {s['n']} {s['F']:.3f} {s['shift']:.2e} {s['bias']:.2e} "
              f"{s['noise_sd']:.2e} {s['cos']:+.2f} {s['bp_node']:6.2f} {s['bp_max']:6.2f} "
              f"{s['lam_ratio']:.2f} {s['total_over_deletion']:.2f}")
    print("summary")
    for key, value in summary.items():
        print(f"  {key}: {value}")
    print("fixed knot (2026-10-19):", {k: round(v, 3) for k, v in fixed_knot.items()})


if __name__ == "__main__":
    main()
