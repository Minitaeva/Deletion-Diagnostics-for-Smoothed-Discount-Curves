#!/usr/bin/env python3
"""Stage B (H7, H8): the Tikhonov estimator against Nelson-Siegel curves on the same replicates.

    python code/scripts/analyse_estimators.py

Writes data/processed/simulation/estimators.json, ESTIMATORS_SUMMARY.md and estimators_by_band.csv.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import analyse_simulation as base  # noqa: E402

STAGE_B = ROOT / "simulation" / "stageB"
ESTIMATORS = ("tikhonov", "ns_fixed", "ns_free")
NSS = ("ns_fixed", "ns_free")
NSS_FAMILY = ("nss_normal", "nss_flat", "nss_inverted")
#: Tikhonov column and Nelson-Siegel column of each comparison: against the observed prices
#: with and without retuning, and against the true prices with and without retuning
COMPARISONS = (("observed", "lbo_rmse", "lbo_rmse"), ("observed_fixed", "lbo_rmse_fixed", "lbo_rmse_fixed"),
               ("true", "lbo_true", "lbo_true"), ("true_fixed", "lbo_true_fixed", "lbo_true_fixed"))
BOOTSTRAP, CHUNK, SEED = 2000, 200, 20261205


def load():
    cells = {}
    for path in sorted(STAGE_B.glob("*.npz")):
        with np.load(path) as d:
            columns = [str(c) for c in d["columns"]]
            cells[str(d["cell"])] = {name: {"values": d[name], "columns": columns} for name in ESTIMATORS}
    return cells


def column(estimator, name):
    return estimator["values"][:, :, estimator["columns"].index(name)]


def ratio_of_medians(a, b, rng):
    """median(a) / median(b) over the (replicate, band) pairs of a cell, with a bootstrap
    interval that resamples replicates; a and b share the replicates."""
    point = float(np.nanmedian(a) / np.nanmedian(b))
    R = a.shape[0]
    draws = []
    for _ in range(0, BOOTSTRAP, CHUNK):
        index = rng.integers(0, R, size=(CHUNK, R))
        draws.append(np.nanmedian(a[index].reshape(CHUNK, -1), axis=1)
                     / np.nanmedian(b[index].reshape(CHUNK, -1), axis=1))
    draws = np.concatenate(draws)
    return point, float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))


def band_medians(values):
    return [float(x) for x in np.nanmedian(values, axis=0)]


def association(a, b):
    """Spearman correlation over the finite (replicate, band) pairs, or None."""
    ok = np.isfinite(a) & np.isfinite(b)
    return float(spearmanr(a[ok], b[ok]).statistic) if ok.sum() >= 10 else None


def cell_record(name, cell, rng):
    tikhonov = cell["tikhonov"]
    shift = {e: np.abs(column(cell[e], "shift_bp")) for e in ESTIMATORS}
    truth, noise = name.rsplit("_", 1)
    record = dict(
        cell=name, truth=truth, noise=noise,
        median_shift_bp={e: float(np.nanmedian(np.nanmedian(shift[e], axis=0))) for e in ESTIMATORS},
        median_shift_bp_tikhonov_fixed=float(np.nanmedian(np.nanmedian(np.abs(column(tikhonov, "shift_bp_fixed")), axis=0))),
        share_bands_where_shift_is_smaller={e: float(np.mean([a < b for a, b in zip(
            band_medians(shift[e]), band_medians(shift["tikhonov"]))])) for e in NSS},
        tau_median=float(np.nanmedian(column(cell["ns_free"], "tau"))),
        median_out_of_sample={e: float(np.nanmedian(column(cell[e], "lbo_rmse"))) for e in ESTIMATORS},
        median_out_of_sample_true={e: float(np.nanmedian(column(cell[e], "lbo_true"))) for e in ESTIMATORS},
        median_in_sample={e: float(np.nanmedian(column(cell[e], "insample_rmse"))) for e in ESTIMATORS},
        median_in_sample_true={e: float(np.nanmedian(column(cell[e], "insample_true"))) for e in ESTIMATORS},
        spearman_shift_out_of_sample={e: association(shift[e], column(cell[e], "lbo_rmse")) for e in ESTIMATORS},
        spearman_shift_out_of_sample_true={e: association(shift[e], column(cell[e], "lbo_true")) for e in ESTIMATORS},
        H7={})
    for e in NSS:
        for label, t_column, e_column in COMPARISONS:
            point, lo, hi = ratio_of_medians(column(tikhonov, t_column), column(cell[e], e_column), rng)
            record["H7"][f"{e}_{label}"] = dict(ratio=point, lo=lo, hi=hi)
    return record


def verdicts(records):
    h8 = {}
    for e in NSS:
        lower = [r["cell"] for r in records if r["median_shift_bp"][e] < r["median_shift_bp"]["tikhonov"]]
        h8[e] = dict(cells_lower=len(lower), cells=len(records), cells_not_lower=[r["cell"] for r in records if r["cell"] not in lower])
    h8["verdict"] = "supported" if all(h8[e]["cells_lower"] == len(records) for e in NSS) else "not supported"
    h7 = {}
    for key in records[0]["H7"]:
        outside = [r for r in records if r["truth"] not in NSS_FAMILY]
        family = [r for r in records if r["truth"] in NSS_FAMILY]
        h7[key] = dict(
            outside_lower=sum(r["H7"][key]["ratio"] < 1 for r in outside), outside=len(outside),
            outside_not_lower=[r["cell"] for r in outside if not r["H7"][key]["ratio"] < 1],
            family_within_10pct=sum(r["H7"][key]["ratio"] <= 1.10 for r in family), family=len(family),
            family_above_10pct=[r["cell"] for r in family if not r["H7"][key]["ratio"] <= 1.10])
    h7["verdict"] = "supported" if all(
        h7[f"{e}_observed"]["outside_lower"] == h7[f"{e}_observed"]["outside"]
        and h7[f"{e}_observed"]["family_within_10pct"] == h7[f"{e}_observed"]["family"] for e in NSS) else "not supported"
    return dict(H7=h7, H8=h8)


def by_band_table(records, cells):
    rows = []
    for r in records:
        cell = cells[r["cell"]]
        for k in range(column(cell["tikhonov"], "n_b").shape[1]):
            bonds = column(cell["tikhonov"], "n_b")[:, k]
            if not np.isfinite(bonds).all():
                continue
            row = dict(cell=r["cell"], truth=r["truth"], noise=r["noise"], band=k, n_b=int(np.median(bonds)))
            for e in ESTIMATORS:
                row[f"shift_bp_{e}"] = band_medians(np.abs(column(cell[e], "shift_bp")))[k]
                row[f"out_of_sample_{e}"] = band_medians(column(cell[e], "lbo_rmse"))[k]
                row[f"out_of_sample_true_{e}"] = band_medians(column(cell[e], "lbo_true"))[k]
            row["shift_bp_tikhonov_fixed"] = band_medians(np.abs(column(cell["tikhonov"], "shift_bp_fixed")))[k]
            rows.append(row)
    return rows


def main():
    cells = load()
    rng = np.random.default_rng(SEED)
    records = [cell_record(name, cell, rng) for name, cell in sorted(cells.items())]
    result = verdicts(records)
    table = by_band_table(records, cells)
    base.OUT.mkdir(parents=True, exist_ok=True)
    (base.OUT / "estimators.json").write_text(json.dumps(dict(**result, replicates=next(iter(cells.values()))["tikhonov"]["values"].shape[0],
                                                           by_cell=records), indent=1), encoding="utf-8")
    pd.DataFrame(table).to_csv(base.OUT / "estimators_by_band.csv", index=False)
    h7, h8 = result["H7"], result["H8"]
    lines = ["# Монте-Карло: стадия B, сравнение оценивателей (H7, H8)", "",
             f"Ячеек: {len(records)}, реплик в ячейке: {next(iter(cells.values()))['tikhonov']['values'].shape[0]}.",
             "Тихонов — с перенастройкой λ по LOO на оставшихся бумагах (основной вариант).", ""]
    for e in NSS:
        v = h8[e]
        lines += [f"**H8, {e}:** ячеек, где медианный сдвиг у NSS меньше, чем у Тихонова: {v['cells_lower']} из {v['cells']}"
                  + (f"; исключения: {', '.join(v['cells_not_lower'])}." if v["cells_not_lower"] else ".")]
    lines += [f"**Вывод H8: {h8['verdict']}.**", ""]
    for e in NSS:
        v = h7[f"{e}_observed"]
        lines += [f"**H7, {e}:** истины вне семейства — ошибка Тихонова ниже в {v['outside_lower']} из {v['outside']} ячейках"
                  + (f" (нет: {', '.join(v['outside_not_lower'])})" if v["outside_not_lower"] else "")
                  + f"; истины семейства — не выше более чем на 10% в {v['family_within_10pct']} из {v['family']}"
                  + (f" (нет: {', '.join(v['family_above_10pct'])})" if v["family_above_10pct"] else "") + "."]
    lines += [f"**Вывод H7: {h7['verdict']}.**", "",
              "## Медианный по корзинам сдвиг кривой, б.п. (H8)", "",
              "| Ячейка | Тихонов | Тихонов, λ фиксировано | NSS τ = 2 | NSS, свободное τ | τ̂ |",
              "|---|---|---|---|---|---|"]
    for r in records:
        m = r["median_shift_bp"]
        lines.append(f"| {r['cell']} | {m['tikhonov']:.2f} | {r['median_shift_bp_tikhonov_fixed']:.2f} | {m['ns_fixed']:.2f} | {m['ns_free']:.2f} | {r['tau_median']:.2f} |")
    lines += ["", "## Отношение медиан вневыборочной ошибки удалённых бумаг, Тихонов / NSS (H7)", "",
              "| Ячейка | наблюдаемые цены: τ = 2 [95%] | свободное τ [95%] | истинные цены: τ = 2 | свободное τ |",
              "|---|---|---|---|---|"]
    for r in records:
        h = r["H7"]
        lines.append(f"| {r['cell']} | {h['ns_fixed_observed']['ratio']:.2f} [{h['ns_fixed_observed']['lo']:.2f}; {h['ns_fixed_observed']['hi']:.2f}] |"
                     f" {h['ns_free_observed']['ratio']:.2f} [{h['ns_free_observed']['lo']:.2f}; {h['ns_free_observed']['hi']:.2f}] |"
                     f" {h['ns_fixed_true']['ratio']:.2f} | {h['ns_free_true']['ratio']:.2f} |")
    lines += ["", "## Описательно: медианы по парам (реплика, корзина)", "",
              "| Ячейка | сдвиг, б.п.: Тихонов / NSS | ошибка наблюдений: Тихонов / NSS | ошибка против истины: Тихонов / NSS |"
              " внутри выборки против истины: Тихонов / NSS | ρ(\\|сдвиг\\|, ошибка): Тихонов / NSS |",
              "|---|---|---|---|---|---|"]
    for r in records:
        a = r["median_shift_bp"]["ns_free"] / r["median_shift_bp"]["tikhonov"]
        b = r["median_out_of_sample"]["ns_free"] / r["median_out_of_sample"]["tikhonov"]
        c = r["median_out_of_sample_true"]["ns_free"] / r["median_out_of_sample_true"]["tikhonov"]
        d = r["median_in_sample_true"]["ns_free"] / r["median_in_sample_true"]["tikhonov"]
        s = r["spearman_shift_out_of_sample"]
        lines.append(f"| {r['cell']} | {r['median_shift_bp']['tikhonov']:.2f} / {r['median_shift_bp']['ns_free']:.2f} (×{a:.2f}) |"
                     f" {r['median_out_of_sample']['tikhonov']:.3f} / {r['median_out_of_sample']['ns_free']:.3f} (×{b:.2f}) |"
                     f" {r['median_out_of_sample_true']['tikhonov']:.3f} / {r['median_out_of_sample_true']['ns_free']:.3f} (×{c:.2f}) |"
                     f" {r['median_in_sample_true']['tikhonov']:.3f} / {r['median_in_sample_true']['ns_free']:.3f} (×{d:.2f}) |"
                     f" {s['tikhonov']:+.2f} / {s['ns_free']:+.2f} |")
    (base.OUT / "ESTIMATORS_SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:10]))


if __name__ == "__main__":
    main()
