#!/usr/bin/env python3
"""Figures of the manuscript from the stored results (data/processed/..., simulation/...).

    python code/scripts/make_figures.py

Vector PDF at the final size, Arial, Okabe-Ito colours; no titles inside the panels.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import analyse_simulation as base  # noqa: E402

PANEL = ROOT / "data" / "processed" / "panel"
OUT = ROOT / "paper" / "figures"
MM = 1 / 25.4
#: the text width of the Springer template is 139 mm; figures are drawn at their final size
TEXT_WIDTH = 139 * MM
BLUE, ORANGE, GREEN, VERMILLION, PURPLE, GREY = "#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#7F7F7F"
TRUTH_STYLE = {"nss_normal": (BLUE, "o"), "nss_flat": (ORANGE, "s"), "nss_inverted": (GREEN, "^"),
               "hump": (VERMILLION, "D"), "empirical": (PURPLE, "v")}
TRUTH_NAME = {"nss_normal": "normal", "nss_flat": "flat", "nss_inverted": "inverted", "hump": "hump",
              "empirical": "empirical"}


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=200)


def style():
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "axes.linewidth": 0.6, "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.minor.width": 0.4,
        "ytick.minor.width": 0.4, "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42, "lines.linewidth": 1.0,
        "axes.titlesize": 8, "figure.dpi": 150,
    })


def panel_tag(ax, text):
    ax.text(-0.02 if ax.get_subplotspec().colspan.start == 0 else 1.02, 1.03, text, transform=ax.transAxes,
            fontsize=8, fontweight="bold", va="bottom", ha="left" if ax.get_subplotspec().colspan.start == 0 else "right")


def fig_predictors():
    """PH1: the size of the shift against the plug-in predictor and against sqrt(F^2 - 1)."""
    markets = (("de", "Germany"), ("nl", "Netherlands"))
    fig, axes = plt.subplots(2, 2, figsize=(TEXT_WIDTH, 112 * MM), sharey="row")
    for row, (kind, label) in enumerate((("plug", r"plug-in predictor $|\widehat{b}_B(t)|$, basis points"),
                                         ("sqrtF", r"amplification factor $\sqrt{F_B(t)^2-1}$"))):
        for col, (market, name) in enumerate(markets):
            h = pd.read_csv(PANEL / f"{market}_headline.csv")
            scale = np.abs(h["shift_bp"] / h["shift_D"])  # first-order: discount factor to basis points
            x = np.abs(h["plug_q"]) * scale if kind == "plug" else np.sqrt(np.maximum(h["F"] ** 2 - 1, 0))
            y, short = np.abs(h["shift_bp"]), (h["band"] == 0).values
            ax = axes[row, col]
            for mask, color, marker, legend in ((~short, BLUE, "o", "interior bands"),
                                                (short, VERMILLION, "s", "shortest band")):
                ax.scatter(np.asarray(x)[mask], y[mask], s=16, c=color, marker=marker, alpha=0.8, linewidths=0,
                           label=legend)
            if kind == "plug":
                lim = [min(np.asarray(x).min(), y.min()) * 0.7, max(np.asarray(x).max(), y.max()) * 1.4]
                ax.plot(lim, lim, color=GREY, lw=0.7, ls=(0, (4, 3)))
                ax.set_xlim(lim)
                ax.set_ylim(lim)
            else:
                ax.set_xlim(0.7, 25)
                ax.set_ylim(0.15, 1200)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.yaxis.set_minor_formatter(NullFormatter())
            ax.set_xlabel(label)
            ax.text(0.03, 0.96, f"$\\rho = {spearmanr(x, y).statistic:.2f}$", transform=ax.transAxes, va="top")
            if row == 0:
                ax.set_title(name, fontsize=8)
            if col == 0:
                ax.set_ylabel(r"$|$shift of the zero rate$|$, basis points")
    axes[0, 0].legend(loc="lower right", handletextpad=0.2, borderaxespad=0.2)
    fig.tight_layout(h_pad=0.6, w_pad=1.0)
    save(fig, "fig_predictors")
    plt.close(fig)


def fig_lambda_path():
    """The smoothing parameter chosen by leave-one-out cross-validation on every day."""
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 50 * MM), sharey=True)
    for ax, (market, name) in zip(axes, (("de", "Germany"), ("nl", "Netherlands"))):
        days = pd.read_csv(PANEL / f"{market}_days.csv", parse_dates=["date"])
        days = days[days["lam"].notna() & days["edf"].notna()]
        ax.scatter(days["date"], days["lam"], s=4, c=BLUE, alpha=0.5, linewidths=0, rasterized=False)
        for year, group in days.groupby(days["date"].dt.year):
            ax.hlines(group["lam"].median(), pd.Timestamp(year, 1, 1), pd.Timestamp(year, 12, 31),
                      color=VERMILLION, lw=1.4)
        ax.set_yscale("log")
        ax.set_ylim(5e-5, 5e9)
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_title(name, fontsize=8)
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.set_xlabel("year")
    axes[0].set_ylabel(r"smoothing parameter $\hat\lambda$")
    fig.tight_layout(w_pad=1.0)
    save(fig, "fig_lambda_path")
    plt.close(fig)


def fig_simulation():
    """(a) share of the bias part by noise level; (b) replicate-wise rank correlations of the shift."""
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 60 * MM), gridspec_kw={"width_ratios": [1.25, 1]})
    cells = base.load("main")
    levels = [0.02, 0.05, 0.10]
    for truth in base.sim_truths() if hasattr(base, "sim_truths") else ("nss_normal", "nss_flat", "nss_inverted", "hump", "empirical"):
        color, marker = TRUTH_STYLE[truth]
        shares = []
        for noise in ("gauss02", "gauss05", "gauss10"):
            c = cells[f"{truth}_{noise}_full_loocv_knot"]
            num, den = base.col(c, "bias_true_q") ** 2, base.col(c, "shift_q") ** 2
            shares.append(np.nanmean(np.nansum(num, axis=1) / np.nansum(den, axis=1)))
        axes[0].plot(levels, shares, color=color, marker=marker, ms=4, label=TRUTH_NAME[truth])
        for noise, marker in (("hetero", "x"), ("t05", "+")):
            c = cells[f"{truth}_{noise}_full_loocv_knot"]
            num, den = base.col(c, "bias_true_q") ** 2, base.col(c, "shift_q") ** 2
            axes[0].plot([0.05], [np.nanmean(np.nansum(num, axis=1) / np.nansum(den, axis=1))], color=color,
                         marker=marker, ms=5, mew=0.9, ls="none")
    axes[0].set_xscale("log")
    axes[0].set_xticks(levels)
    axes[0].set_xticklabels(["0.02", "0.05", "0.10"])
    axes[0].xaxis.set_minor_formatter(NullFormatter())
    axes[0].set_xlim(0.016, 0.13)
    axes[0].set_ylim(0, 1)
    axes[0].set_xlabel(r"price noise $\sigma$")
    axes[0].set_ylabel("bias share of the mean square of the shift")
    axes[0].legend(loc="lower left", ncol=2, columnspacing=0.8, handletextpad=0.4, handlelength=1.2)
    data = []
    for truth in ("hump", "nss_flat"):
        c = cells[f"{truth}_gauss05_full_loocv_knot"]
        rho = base.replicate_correlations(c)
        data += [rho["plug"], rho["sqrtF"]]
    positions = [1, 2, 4, 5]
    box = axes[1].boxplot(data, positions=positions, widths=0.6, patch_artist=True, showfliers=False,
                          medianprops={"color": "black", "lw": 0.9})
    for patch, color in zip(box["boxes"], (BLUE, GREY, BLUE, GREY)):
        patch.set_facecolor(color)
        patch.set_alpha(0.55 if color == GREY else 0.8)
        patch.set_linewidth(0.6)
    for artist in box["whiskers"] + box["caps"]:
        artist.set_linewidth(0.6)
    axes[1].axvline(3, color=GREY, lw=0.5)
    axes[1].set_xticks(positions)
    axes[1].set_xticklabels(["plug-in", r"$\sqrt{F^2-1}$", "plug-in", r"$\sqrt{F^2-1}$"], rotation=30, ha="right")
    axes[1].text(1.5, 1.06, "hump", ha="center", va="bottom")
    axes[1].text(4.5, 1.06, "flat", ha="center", va="bottom")
    axes[1].set_ylim(-0.3, 1.24)
    axes[1].set_xlim(0.3, 5.7)
    axes[1].set_ylabel(r"Spearman $\rho$ with $|$shift$|$")
    fig.tight_layout(w_pad=1.5)
    save(fig, "fig_simulation")
    plt.close(fig)


def fig_estimators():
    """Stage B: stability (shift) against accuracy (out-of-sample error) of the two estimators."""
    cells = {}
    for path in sorted((ROOT / "simulation" / "stageB").glob("*.npz")):
        with np.load(path) as d:
            columns = [str(c) for c in d["columns"]]
            cells[str(d["cell"])] = {f"{name}_{c}": d[name][:, :, columns.index(c)]
                                     for name in ("tikhonov", "ns_free") for c in ("shift_bp", "lbo_true")}
    fig, ax = plt.subplots(figsize=(104 * MM, 92 * MM))
    for name, cell in cells.items():
        truth = name.rsplit("_", 1)[0]
        color, _ = TRUTH_STYLE[truth]
        tikhonov = (np.nanmedian(np.abs(cell["tikhonov_shift_bp"])), np.nanmedian(cell["tikhonov_lbo_true"]))
        ns = (np.nanmedian(np.abs(cell["ns_free_shift_bp"])), np.nanmedian(cell["ns_free_lbo_true"]))
        ax.plot([tikhonov[0], ns[0]], [tikhonov[1], ns[1]], color=color, lw=0.6, alpha=0.6)
        ax.scatter(*tikhonov, s=22, c=color, marker="o", linewidths=0.5, edgecolors="white", zorder=3)
        ax.scatter(*ns, s=24, c=color, marker="^", linewidths=0.5, edgecolors="white", zorder=3)
    for truth, (color, _) in TRUTH_STYLE.items():
        ax.scatter([], [], c=color, marker="s", label=TRUTH_NAME[truth])
    ax.scatter([], [], c="black", marker="o", label="Tikhonov (circles)")
    ax.scatter([], [], c="black", marker="^", label="Nelson-Siegel (triangles)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"median $|$shift of the zero rate$|$, basis points")
    ax.set_ylabel("median out-of-sample error of the\ndeleted bonds' prices, noise-free")
    ax.legend(loc="upper left", ncol=2, columnspacing=0.8, handletextpad=0.4, handlelength=1.2, borderaxespad=0.3)
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_ylim(top=ax.get_ylim()[1] * 4)
    fig.tight_layout()
    save(fig, "fig_estimators")
    plt.close(fig)


def main():
    style()
    OUT.mkdir(parents=True, exist_ok=True)
    fig_predictors()
    fig_lambda_path()
    fig_simulation()
    fig_estimators()
    print("figures written to", OUT)


if __name__ == "__main__":
    main()
