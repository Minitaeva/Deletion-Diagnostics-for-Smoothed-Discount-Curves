#!/usr/bin/env python3
"""H6, weighted variant: coverage of the plug-in bound with and without the true weights.

    python code/scripts/analyse_weighted.py

Pairs every heteroscedastic cell of the weighted run with its stage A twin (same replicates)
and writes data/processed/simulation/weighted_hetero.json and WEIGHTED_SUMMARY.md.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import analyse_simulation as base  # noqa: E402

WEIGHTED = ROOT / "simulation" / "weighted_hetero"
BOOTSTRAP, SEED = 2000, 20261205


def paired_difference(inside_w, inside_u, rng):
    """Mean coverage difference over the pairs of a cell and a bootstrap interval that
    resamples replicates (bands move with their replicate)."""
    ok = np.isfinite(inside_w) & np.isfinite(inside_u)
    diff, count = np.where(ok, inside_w - inside_u, 0.0), ok.sum(axis=1)
    diff, count = diff[count > 0], count[count > 0]
    index = rng.integers(0, len(count), size=(BOOTSTRAP, len(count)))
    draws = diff[index].sum(axis=(1, 2)) / count[index].sum(axis=1)
    return (float(diff.sum() / count.sum()), float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975)))


def same_replicates(w, u):
    """Whether two runs share their replicates: the numbers of deleted bonds agree band by band.
    They vary between replicates in the thin design, so a shift of the replicates by one shows."""
    return w["bands"].shape == u["bands"].shape and np.array_equal(base.col(w, "n_b"), base.col(u, "n_b"), equal_nan=True)


def pair_rows(name, inside_w, inside_u):
    """Coverage of both variants in every band of a cell, with intervals over replicates."""
    rows = []
    for k in range(inside_w.shape[1]):
        x, y = inside_w[:, k], inside_u[:, k]
        ok = np.isfinite(x) & np.isfinite(y)
        n = int(ok.sum())
        if n < 100:
            continue
        x, y = x[ok], y[ok]
        d = x - y
        se = float(d.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0
        rows.append(dict(
            cell=name, band=k, n=n, weighted=float(x.mean()), unweighted=float(y.mean()),
            lower_weighted=float(x.mean() - base.Z * np.sqrt(x.mean() * (1 - x.mean()) / n)),
            lower_unweighted=float(y.mean() - base.Z * np.sqrt(y.mean() * (1 - y.mean()) / n)),
            difference=float(d.mean()), lo=float(d.mean() - base.Z * se), hi=float(d.mean() + base.Z * se)))
    return rows


def summary(rows, variant):
    coverage = np.array([r[variant] for r in rows])
    lower = np.array([r["lower_" + variant] for r in rows])
    return dict(pairs=len(rows), share_lower_ci_above_95=float((lower >= 0.95).mean()),
                mean=float(coverage.mean()), median=float(np.median(coverage)), min=float(coverage.min()),
                share_within_2pp_of_95=float((np.abs(coverage - 0.95) <= 0.02).mean()))


def main():
    weighted = base.load("weighted_hetero", WEIGHTED)
    plain = base.load("main")
    rng = np.random.default_rng(SEED)
    rows, cells = [], []
    for name, w in sorted(weighted.items()):
        u = plain[name]
        if not same_replicates(w, u):
            raise RuntimeError(f"{name}: the replicates of the two runs do not pair")
        record = dict(cell=name)
        for kind, oracle in (("plugin", False), ("oracle", True)):
            inside_w, inside_u = base.coverage(w, oracle), base.coverage(u, oracle)
            point, lo, hi = paired_difference(inside_w, inside_u, rng)
            record[kind] = dict(weighted=float(np.nanmean(inside_w)), unweighted=float(np.nanmean(inside_u)),
                                difference=point, lo=lo, hi=hi)
            if not oracle:
                rows += pair_rows(name, inside_w, inside_u)
        for key, column in (("sigma_hat", "sigma_hat"), ("edf", "edf"), ("lambda", "lam")):
            record[key] = dict(weighted=float(np.nanmedian(base.rcol(w, column))),
                               unweighted=float(np.nanmedian(base.rcol(u, column))))
        record["shift_bp"] = dict(weighted=float(np.nanmedian(np.abs(base.col(w, "shift_bp_node")))),
                                  unweighted=float(np.nanmedian(np.abs(base.col(u, "shift_bp_node")))))
        cells.append(record)
    result = dict(cells=len(cells), pairs=len(rows),
                  weighted=summary(rows, "weighted"), unweighted=summary(rows, "unweighted"),
                  mean_difference=float(np.mean([r["difference"] for r in rows])),
                  significantly_better=int(sum(r["lo"] > 0 for r in rows)),
                  significantly_worse=int(sum(r["hi"] < 0 for r in rows)),
                  cells_with_lower_coverage=[c["cell"] for c in cells if c["plugin"]["hi"] < 0],
                  cells_with_higher_coverage=[c["cell"] for c in cells if c["plugin"]["lo"] > 0])
    not_worse = (result["weighted"]["share_lower_ci_above_95"] >= result["unweighted"]["share_lower_ci_above_95"]
                 and result["weighted"]["mean"] >= result["unweighted"]["mean"])
    result["verdict"] = "supported" if not_worse else "not supported"
    base.OUT.mkdir(parents=True, exist_ok=True)
    (base.OUT / "weighted_hetero.json").write_text(
        json.dumps(dict(H6_weighted=result, by_pair=rows, by_cell=cells), indent=1), encoding="utf-8")
    w, u = result["weighted"], result["unweighted"]
    lines = ["# Монте-Карло: взвешенный вариант для гетероскедастичного шума (H6)", "",
             f"Ячеек: {result['cells']}; пар (ячейка, корзина): {result['pairs']}; реплики те же, что в стадии A.", "",
             "| Вариант | доля пар с нижней границей ≥ 95% | среднее покрытие | медиана | минимум |", "|---|---|---|---|---|",
             f"| невзвешенный | {u['share_lower_ci_above_95']:.3f} | {u['mean']:.4f} | {u['median']:.4f} | {u['min']:.4f} |",
             f"| взвешенный (истинные σ_i) | {w['share_lower_ci_above_95']:.3f} | {w['mean']:.4f} | {w['median']:.4f} | {w['min']:.4f} |", "",
             f"Средняя разность покрытия (взвешенный − невзвешенный) по парам: {result['mean_difference']:+.4f}; "
             f"пар со значимо лучшим покрытием: {result['significantly_better']}, со значимо худшим: {result['significantly_worse']}.", "",
             f"**Вывод по записанному критерию: {result['verdict']}.**", "",
             "| Ячейка | plug-in: невзвеш. | взвеш. | разность [95%] | оракул: невзвеш. | взвеш. | σ̂ невзвеш. | σ̂ взвеш. | медиана \\|сдвиг\\|, б.п.: невзвеш. | взвеш. |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for c in cells:
        p, o = c["plugin"], c["oracle"]
        lines.append(f"| {c['cell']} | {p['unweighted']:.3f} | {p['weighted']:.3f} | {p['difference']:+.3f} [{p['lo']:+.3f}; {p['hi']:+.3f}] |"
                     f" {o['unweighted']:.3f} | {o['weighted']:.3f} | {c['sigma_hat']['unweighted']:.4f} | {c['sigma_hat']['weighted']:.3f} |"
                     f" {c['shift_bp']['unweighted']:.2f} | {c['shift_bp']['weighted']:.2f} |")
    (base.OUT / "WEIGHTED_SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:12]))


if __name__ == "__main__":
    main()
