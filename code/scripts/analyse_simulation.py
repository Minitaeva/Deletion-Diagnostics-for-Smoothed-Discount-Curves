#!/usr/bin/env python3
"""Evaluate the preregistered hypotheses (docs/PREREGISTRATION_MC.md) on stage A.

    python code/scripts/analyse_simulation.py

Writes data/processed/simulation/hypotheses.json and SIMULATION_SUMMARY.md.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, spearmanr

ROOT = Path(__file__).resolve().parents[2]
SIM = ROOT / "simulation" / "stageA"
OUT = ROOT / "data" / "processed" / "simulation"
Z = 1.959964
SIGMA = {"gauss02": 0.02, "gauss05": 0.05, "gauss10": 0.10}


def parts(name):
    """(truth, noise, design, mode, pricing) of a cell name; truth names contain underscores."""
    return name.rsplit("_", 4)


def load(stage, folder=None):
    cells = {}
    for path in sorted((folder or SIM / stage).glob("*.npz")):
        with np.load(path) as d:
            cells[str(d["cell"])] = {"bands": d["bands"], "reps": d["reps"],
                                     "columns": [str(c) for c in d["columns"]],
                                     "repcols": [str(c) for c in d["replicate_columns"]]}
    return cells


def col(cell, name):
    return cell["bands"][:, :, cell["columns"].index(name)]


def rcol(cell, name):
    return cell["reps"][:, cell["repcols"].index(name)]


def mean_ci(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return np.nan, np.nan, np.nan, len(x)
    se = x.std(ddof=1) / np.sqrt(len(x))
    return float(x.mean()), float(x.mean() - Z * se), float(x.mean() + Z * se), len(x)


def h1(cells):
    stats, per_band, flagged = [], {}, []
    for name, c in cells.items():
        shift, bias = col(c, "shift_q"), col(c, "bias_true_q")
        for k in range(10):
            s, b = shift[:, k], bias[:, k]
            ok = np.isfinite(s) & np.isfinite(b)
            if ok.sum() < 100:
                continue
            diff = s[ok] - b[ok]
            se = diff.std(ddof=1) / np.sqrt(ok.sum())
            stat = float(abs(diff.mean()) / se) if se > 0 else 0.0
            stats.append(stat)
            per_band.setdefault(k, []).append(stat)
            if stat > 3:
                flagged.append(dict(cell=name, band=k, stat=stat, mean_diff=float(diff.mean()), se=float(se)))
    stats = np.array(stats)
    return dict(pairs=int(len(stats)), violations=int((stats > 3).sum()),
                max_stat=float(stats.max()), share_within_2=float((stats <= 2).mean()),
                max_stat_by_band={int(k): float(max(v)) for k, v in sorted(per_band.items())},
                flagged=flagged)


def h2(cells):
    ratios, violations, n = [], 0, 0
    for name, c in cells.items():
        noise, bound = col(c, "noise_q"), col(c, "var_bound")
        for k in range(10):
            x, b = noise[:, k], bound[:, k]
            ok = np.isfinite(x) & np.isfinite(b)
            if ok.sum() < 100:
                continue
            x, b = x[ok], b[ok]
            rel_se = np.std(x ** 2, ddof=1) / np.mean(x ** 2) / np.sqrt(len(x))
            var = x.var(ddof=1)
            limit = b.mean() * (1 + 3 * rel_se)
            n += 1
            violations += var > limit
            ratios.append(var / b.mean())
    ratios = np.array(ratios)
    return dict(pairs=n, violations=int(violations), ratio_quantiles={str(q): float(np.quantile(ratios, q))
                for q in (0.05, 0.25, 0.5, 0.75, 0.95)})


PREDICTORS = {
    "plug": lambda c: np.abs(col(c, "plug_q")),
    "sqrtF": lambda c: np.sqrt(np.maximum(col(c, "F") ** 2 - 1, 0)),
    "n_b": lambda c: col(c, "n_b"),
    "eta": lambda c: col(c, "eta"),
    "combined": lambda c: np.abs(col(c, "plug_q")) + Z * np.sqrt(
        np.maximum(col(c, "v_q") * (col(c, "F") ** 2 - 1), 0)) * rcol(c, "sigma_hat")[:, None],
}


def rowwise_rank_correlation(x, y):
    """Spearman correlation of every row of x and y; NaN where it is undefined."""
    ok = np.isfinite(x) & np.isfinite(y)
    safe = np.where(ok, 0.0, np.nan)
    rx = rankdata(np.where(ok, x, safe), axis=1, nan_policy="omit")
    ry = rankdata(np.where(ok, y, safe), axis=1, nan_policy="omit")
    n = ok.sum(axis=1)
    rx, ry = np.where(ok, rx, 0.0), np.where(ok, ry, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        dx = np.where(ok, rx - rx.sum(axis=1)[:, None] / n[:, None], 0.0)
        dy = np.where(ok, ry - ry.sum(axis=1)[:, None] / n[:, None], 0.0)
        r = (dx * dy).sum(axis=1) / np.sqrt((dx * dx).sum(axis=1) * (dy * dy).sum(axis=1))
    r[(n < 3) | ~np.isfinite(r)] = np.nan
    return r


def replicate_correlations(c, predictors=("plug", "sqrtF", "n_b", "eta", "combined")):
    y = np.abs(col(c, "shift_bp_node"))
    return {p: rowwise_rank_correlation(PREDICTORS[p](c), y) for p in predictors}


def h3(cells, restrict=lambda name: True):
    rows = []
    for name, c in cells.items():
        if not restrict(name):
            continue
        rho = replicate_correlations(c)
        diff = rho["plug"] - rho["sqrtF"]
        mean, lo, hi, n = mean_ci(diff)
        rows.append(dict(cell=name, diff=mean, lo=lo, hi=hi, n=n,
                         **{f"rho_{p}": mean_ci(rho[p])[0] for p in rho}))
    positive = sum(r["lo"] > 0 for r in rows)
    negative = sum(r["hi"] < 0 for r in rows)
    return dict(cells=len(rows), confirmed=positive, refuted=negative, undetermined=len(rows) - positive - negative,
                share_confirmed=positive / max(len(rows), 1), rows=rows)


def coverage(c, oracle=True):
    shift = np.abs(col(c, "shift_q"))
    if oracle:
        bound = np.abs(col(c, "bias_true_q")) + Z * np.sqrt(col(c, "var_bound"))
    else:
        bound = np.abs(col(c, "plug_q")) + Z * np.sqrt(
            np.maximum(col(c, "v_q") * (col(c, "F") ** 2 - 1), 0)) * rcol(c, "sigma_hat")[:, None]
    inside = (shift <= bound).astype(float)
    inside[~np.isfinite(shift) | ~np.isfinite(bound)] = np.nan
    return inside


def h3prime(cells):
    out = {"oracle": {}, "plugin": {}}
    for kind, oracle in (("oracle", True), ("plugin", False)):
        lows, means, by_noise = [], [], {}
        for name, c in cells.items():
            if not name.endswith("knot"):
                continue
            inside = coverage(c, oracle)
            for k in range(10):
                x = inside[:, k]
                x = x[np.isfinite(x)]
                if len(x) < 100:
                    continue
                se = np.sqrt(x.mean() * (1 - x.mean()) / len(x))
                lows.append(x.mean() - Z * se)
                means.append(x.mean())
                by_noise.setdefault(parts(name)[1], []).append(x.mean())
        lows, means = np.array(lows), np.array(means)
        if len(means) == 0:  # the oracle bound needs a truth on the knots
            out[kind] = dict(pairs=0, share_lower_ci_above_95=None, min_mean=None, mean=None, mean_by_noise={})
            continue
        out[kind] = dict(pairs=len(means), share_lower_ci_above_95=float((lows >= 0.95).mean()),
                         min_mean=float(means.min()), mean=float(means.mean()),
                         mean_by_noise={k: float(np.mean(v)) for k, v in sorted(by_noise.items())})
    return out


def h4(cells):
    result = {"oracle_slope": {}, "loocv_bias_share": {}}
    bands = {}
    for name, c in cells.items():
        truth, noise, design, mode, _ = parts(name)
        if mode != "oracle" or noise not in SIGMA:
            continue
        curv = rcol(c, "curvature")[0]
        for k in range(10):
            b, nz = col(c, "bias_true_q")[:, k], col(c, "noise_q")[:, k]
            ok = np.isfinite(b) & np.isfinite(nz)
            if ok.sum() < 100:
                continue
            ratio = np.sqrt(np.mean(b[ok] ** 2) / max(np.mean(nz[ok] ** 2), 1e-300))
            if ratio > 0 and np.isfinite(ratio):
                bands.setdefault(k, []).append((np.log(curv / SIGMA[noise]), np.log(ratio)))
    def slope(points):
        x, y = np.array([p[0] for p in points]), np.array([p[1] for p in points])
        X = np.c_[np.ones_like(x), x]
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        resid = y - X @ beta
        se = np.sqrt(resid.var(ddof=2) * np.linalg.inv(X.T @ X)[1, 1])
        return float(beta[1]), float(beta[1] - Z * se), float(beta[1] + Z * se), len(x)
    for k, pts in sorted(bands.items()):
        result["oracle_slope"][f"band_{k}"] = slope(pts)
    result["oracle_slope"]["bands_1_9_pooled"] = slope([p for k, pts in bands.items() if k >= 1 for p in pts])
    # loocv mode: bias share against the noise level, replicate by replicate
    # bias share of the mean square of the shift, replicate by replicate (ratio of sums)
    sums = {}
    for name, c in cells.items():
        truth, noise, design, mode, _ = parts(name)
        if mode != "loocv" or noise not in SIGMA:
            continue
        num, den = col(c, "bias_true_q") ** 2, col(c, "shift_q") ** 2
        acc = sums.setdefault(noise, [np.zeros(len(num)), np.zeros(len(num))])
        acc[0] += np.nansum(num, axis=1)
        acc[1] += np.nansum(den, axis=1)
    levels = sorted(sums, key=lambda s: SIGMA[s])
    R = min(len(sums[s][0]) for s in levels)
    table = np.array([[sums[s][0][r] / sums[s][1][r] for s in levels] for r in range(R)])
    rho = np.array([spearmanr(np.arange(len(levels)), row).statistic if np.ptp(row) > 0 else np.nan
                    for row in table])
    result["loocv_bias_share"] = dict(
        mean_share_by_noise={s: float(np.nanmean(table[:, i])) for i, s in enumerate(levels)},
        spearman_vs_sigma=mean_ci(rho), replicates=R,
    )
    return result


def h5(cells):
    rows = []
    for name, c in cells.items():
        if not name.endswith("loocv_knot"):
            continue
        ratio = col(c, "lam_new") / rcol(c, "lam")[:, None]
        ratio = ratio[np.isfinite(ratio)]
        share = np.abs(col(c, "retune_q")) / np.abs(col(c, "shift_q"))
        total = np.abs(col(c, "total_q")) / np.abs(col(c, "shift_q"))
        sel = rcol(c, "lam")
        rows.append(dict(cell=name, iqr_spread=float(np.quantile(ratio, .75) / np.quantile(ratio, .25)),
                         median_retune_over_deletion=float(np.nanmedian(share)),
                         total_q05=float(np.nanquantile(total, .05)), total_q95=float(np.nanquantile(total, .95)),
                         lam_q05=float(np.quantile(sel, .05)), lam_q50=float(np.quantile(sel, .50)),
                         lam_q95=float(np.quantile(sel, .95))))
    return dict(cells=len(rows), share_iqr_wider_than_x4=float(np.mean([r["iqr_spread"] > 4 for r in rows])),
                share_median_retune_above_01=float(np.mean([r["median_retune_over_deletion"] > 0.1 for r in rows])),
                rows=rows)


def descriptive(cells):
    rows = []
    for name, c in cells.items():
        lam = rcol(c, "lam")
        shift_bp = np.abs(col(c, "shift_bp_node"))
        rows.append(dict(cell=name, lam_median=float(np.nanmedian(lam)),
                         lam_q05=float(np.nanquantile(lam, .05)), lam_q95=float(np.nanquantile(lam, .95)),
                         sigma_hat=float(np.nanmedian(rcol(c, "sigma_hat"))), edf=float(np.nanmedian(rcol(c, "edf"))),
                         F_band0=float(np.nanmedian(col(c, "F")[:, 0])), F_bands_1_9=float(np.nanmedian(col(c, "F")[:, 1:])),
                         shift_bp_band0=float(np.nanmedian(shift_bp[:, 0])),
                         shift_bp_bands_1_9=float(np.nanmedian(shift_bp[:, 1:])),
                         max_bp=float(np.nanquantile(col(c, "shift_bp_max"), .95)),
                         cos_abs_median=float(np.nanmedian(np.abs(col(c, "cos")))),
                         ratio_cert_median=float(np.nanmedian(col(c, "ratio_cert")))))
    return rows


def main():
    main_cells, cont_cells = load("main"), load("continuous")
    knot = {n: c for n, c in main_cells.items()}
    is_loocv = lambda n: parts(n)[3] == "loocv" and n.endswith("knot")
    results = {
        "cells_main": len(main_cells), "cells_continuous": len(cont_cells),
        "H1": h1(knot), "H2": h2(knot),
        "H3": h3(knot, is_loocv), "H3_by_noise": h3(knot, lambda n: is_loocv(n) and parts(n)[1] in ("hetero", "t05")),
        "H3_thin": h3(knot, lambda n: is_loocv(n) and parts(n)[2] == "thin"),
        "H3_oracle": h3(knot, lambda n: parts(n)[3] == "oracle"),
        "H3_continuous_layer": h3(cont_cells),
        "H3prime": h3prime(knot), "H3prime_continuous_plugin": h3prime(cont_cells).get("plugin"),
        "H4": h4(knot), "H5": h5(knot), "descriptive": descriptive({**knot, **cont_cells}),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "hypotheses.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    lines = ["# Монте-Карло: результаты по пре-регистрации", "",
             f"Ячеек: основной факториал {len(main_cells)}, слой рассогласования {len(cont_cells)}.", ""]
    r1, r2, r3 = results["H1"], results["H2"], results["H3"]
    lines += [f"**H1.** Пар (ячейка, корзина): {r1['pairs']}; нарушений на уровне 3 SE: {r1['violations']}; максимум статистики {r1['max_stat']:.2f}.", "",
              f"**H2.** Пар: {r2['pairs']}; нарушений: {r2['violations']}; отношение «дисперсия / граница»: медиана {r2['ratio_quantiles']['0.5']:.3f}, 5–95%: {r2['ratio_quantiles']['0.05']:.3f}–{r2['ratio_quantiles']['0.95']:.3f}.", "",
              f"**H3.** Ячеек loocv: {r3['cells']}; подтверждено (интервал разности выше нуля): {r3['confirmed']}; опровергнуто (интервал ниже нуля): {r3['refuted']}; не определено: {r3['undetermined']}.", ""]
    lines += ["| Ячейка | ρ plug-in | ρ sqrt(F²−1) | ρ n_b | ρ η | разность и 95% интервал |", "|---|---|---|---|---|---|"]
    for r in r3["rows"]:
        lines.append(f"| {r['cell']} | {r['rho_plug']:+.2f} | {r['rho_sqrtF']:+.2f} | {r['rho_n_b']:+.2f} | {r['rho_eta']:+.2f} | {r['diff']:+.3f} [{r['lo']:+.3f}; {r['hi']:+.3f}] |")
    hp = results["H3prime"]
    lines += ["", f"**H3′.** Оракульная граница: доля пар с нижней границей ≥ 95%: {hp['oracle']['share_lower_ci_above_95']:.3f}; минимальное покрытие {hp['oracle']['min_mean']:.3f}. Подключаемая: то же {hp['plugin']['share_lower_ci_above_95']:.3f}, среднее по шумам {hp['plugin']['mean_by_noise']}.", ""]
    r4 = results["H4"]
    s = r4["oracle_slope"]["bands_1_9_pooled"]
    lines += [f"**H4.** Наклон в режиме oracle (корзины 1–9): {s[0]:+.2f} [{s[1]:+.2f}; {s[2]:+.2f}]. Доля смещения по шумам (loocv): {r4['loocv_bias_share']['mean_share_by_noise']}; корреляция с σ: {r4['loocv_bias_share']['spearman_vs_sigma']}.", ""]
    r5 = results["H5"]
    lines += [f"**H5.** Доля ячеек с размахом λ′/λ шире ×4: {r5['share_iqr_wider_than_x4']:.2f}; доля ячеек с медианой |перенастройка|/|удаление| > 0,1: {r5['share_median_retune_above_01']:.2f}.", ""]
    (OUT / "SIMULATION_SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[:14]))


if __name__ == "__main__":
    main()
