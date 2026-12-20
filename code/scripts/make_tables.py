#!/usr/bin/env python3
"""Bodies of the manuscript's tables, generated from the stored results.

    python code/scripts/make_tables.py

Every file in paper/tables/ holds the rows of one table; the surrounding environment and
the caption are in the text. Numbers are never typed by hand.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SIM = ROOT / "data" / "processed" / "simulation"
PANEL = ROOT / "data" / "processed" / "panel"
OUT = ROOT / "paper" / "tables"
TRUTHS = (("nss_normal", "normal"), ("nss_flat", "flat"), ("nss_inverted", "inverted"), ("hump", "hump"),
          ("empirical", "empirical"))
MARKETS = (("de", "Germany"), ("nl", "Netherlands"))
#: how a market is named in a generated sentence: the country, the adjective
PHRASES = {"de": ("Germany", "German"), "nl": ("the Netherlands", "Dutch")}


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def count(median):
    """The median of a count over 24 dates can be a half-integer; it is printed as it is."""
    return f"{median:.0f}" if float(median).is_integer() else f"{median:.1f}"


def panel():
    analysis = {market: load(PANEL / f"{market}_analysis.json") for market, _ in MARKETS}
    # headline cross-sections: medians over the 24 quarterly dates
    rows = []
    bands_de = len(analysis["de"]["headline"]["F"])
    bands_nl = len(analysis["nl"]["headline"]["F"])
    for k in range(max(bands_de, bands_nl)):
        cells = []
        for market, width in (("de", 1), ("nl", 2)):
            head = analysis[market]["headline"]
            keys = sorted(head["F"], key=int)  # keyed by the first year of the band
            if k < len(keys):
                start = int(keys[k])
                label = f"$[{start}, {start + width})$"
                cells += [label, count(head['n_removed'][keys[k]]['median']), f"{head['F'][keys[k]]['median']:.2f}",
                          f"{head['shift_bp_abs'][keys[k]]['median']:.2f}"]
            elif market == "nl":
                cells += ["", "", "", ""]
        rows.append(" & ".join(cells) + r" \\")
    (OUT / "headline_bands.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")

    # PH1, PH2 and the retuning of the smoothing parameter
    def ci(x, digits=3):
        return f"${x['estimate']:.{digits}f}$ [{x['lower']:.{digits}f}; {x['upper']:.{digits}f}]"

    rows = []
    for key, name in (("inside_dates", "across bands within dates"), ("inside_bands", "across dates within bands")):
        rows.append(r"\multicolumn{3}{@{}l}{\emph{Rank correlation of $|$shift$|$: %s}} \\" % name)
        for field, label in (("rho_plug", "plug-in predictor $|\\widehat b_B(t)|$"), ("rho_factor", "$\\sqrt{F_B(t)^2-1}$"),
                             ("difference", "difference")):
            rows.append(f"{label} & " + " & ".join(ci(analysis[m]["PH1"][key][field]) for m, _ in MARKETS) + r" \\")
    rows.append(r"\midrule")
    ph2 = [analysis[m]["PH2"] for m, _ in MARKETS]
    rows.append("band-days & " + " & ".join(f"{p['band_days']}" for p in ph2) + r" \\")
    rows.append("coverage of the a priori bound & " + " & ".join(ci(p["coverage"]) for p in ph2) + r" \\")
    rows.append("coverage without the plug-in term & " + " & ".join(ci(p["coverage_without_plug_in"]) for p in ph2)
                + r" \\")
    import pandas as pd
    retune = []
    for market, _ in MARKETS:
        frame = pd.read_csv(PANEL / f"{market}_bands.csv")
        ratio = np.abs(frame["retune_q"]) / np.abs(frame["deletion_q"])
        total = np.abs(frame["total_q"]) / np.abs(frame["deletion_q"])
        ratio, total = ratio[np.isfinite(ratio)], total[np.isfinite(total)]
        retune.append((np.median(ratio), np.quantile(ratio, 0.95), np.quantile(total, 0.95), int(np.isfinite(frame["shift_D"]).sum())))
    rows.append("band-days, whole panel & " + " & ".join(f"{r[3]:,}".replace(",", "\\,") for r in retune) + r" \\")
    rows.append("median $|$retuning$|\\,/\\,|$deletion$|$ & " + " & ".join(f"{r[0]:.3f}" for r in retune) + r" \\")
    rows.append("95\\% quantile & " + " & ".join(f"{r[1]:.2f}" for r in retune) + r" \\")
    rows.append("95\\% quantile of $|$full shift$|\\,/\\,|$deletion$|$ & "
                + " & ".join(f"{r[2]:.2f}" for r in retune) + r" \\")
    (OUT / "panel_tests.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")


def simulation():
    h = load(SIM / "hypotheses.json")
    w = load(SIM / "weighted_hetero.json")["H6_weighted"]
    e = load(SIM / "estimators.json")
    h1 = h["H1"]
    by_mode = {"oracle": 0, "loocv": 0}
    for item in h1["flagged"]:
        by_mode["oracle" if item["cell"].endswith("_oracle_knot") else "loocv"] += 1
    pairs_per_mode = h1["pairs"] // 2          # the two modes have the same number of cells and bands
    assert h1["pairs"] % 2 == 0 and sum(by_mode.values()) == h1["violations"]
    r2, r3, r3p, r4, r5 = h["H2"], h["H3"], h["H3prime"], h["H4"], h["H5"]

    def h3(res):
        return f"{res['confirmed']} of {res['cells']}"

    q = r2["ratio_quantiles"]
    share = r4["loocv_bias_share"]["mean_share_by_noise"]
    slope = r4["oracle_slope"]["bands_1_9_pooled"]
    h7, h8 = e["H7"], e["H8"]
    # second registered part of H4: rank correlation of the bias share with the noise level under cross-validation
    correlation = r4["loocv_bias_share"]["spearman_vs_sigma"]
    assert correlation[1] < correlation[0] < correlation[2] < 0
    rows = [
        rf"Identity of the bias part & {h1['pairs']} pairs; deviations beyond three standard errors: {h1['violations']}"
        rf" ({by_mode['oracle']} of {pairs_per_mode} with fixed $\lambda$, {by_mode['loocv']} of {pairs_per_mode} with $\lambda$ by cross-validation) & "
        rf"holds with fixed $\lambda$ \\",
        rf"Variance bound & {r2['pairs']} pairs, {r2['violations']} violations; variance over bound: median {q['0.5']:.2f}, "
        rf"5--95\% ${q['0.05']:.3f}$--${q['0.95']:.2f}$ & holds (conservative) \\",
        rf"Plug-in predictor ranks the shift better than $\sqrt{{F^2-1}}$ & {h3(r3)} cells confirmed, {r3['refuted']} refuted & confirmed \\",
        rf"A priori bound covers at least 95\% & oracle bound: {r3p['oracle']['share_lower_ci_above_95']:.3f} of pairs, minimum "
        rf"{r3p['oracle']['min_mean']:.3f}; plug-in bound: {r3p['plugin']['share_lower_ci_above_95']:.3f}, minimum "
        rf"{r3p['plugin']['min_mean']:.3f} & oracle: confirmed; plug-in: descriptive \\",
        rf"Bias-to-noise ratio proportional to curvature over noise & slope {slope[0]:.2f} [{slope[1]:.2f}; {slope[2]:.2f}] "
        rf"against 1; rank correlation of the bias share with $\sigma$ ${correlation[0]:.2f}$ "
        rf"[${correlation[1]:.2f}$; ${correlation[2]:.2f}$], where a positive one was registered; "
        rf"bias share {share['gauss02']:.2f}, {share['gauss05']:.2f}, {share['gauss10']:.2f} at $\sigma = 0.02, 0.05, 0.10$ "
        rf"& refuted \\",
        rf"Retuning of $\lambda$ & interquartile range of $\lambda'/\lambda$ wider than a factor 4 in "
        rf"{r5['share_iqr_wider_than_x4'] * r5['cells']:.0f} of {r5['cells']} cells against at least {r5['cells'] // 2}; median $|$retuning$|/|$deletion$|$ above 0.1 in "
        rf"{r5['share_median_retune_above_01'] * r5['cells']:.0f} against at least {round(0.75 * r5['cells'])} & refuted \\",
        rf"Robustness & heteroscedastic and heavy-tailed noise: {h3(h['H3_by_noise'])}, {h['H3_by_noise']['refuted']} refuted; "
        rf"thin design: {h3(h['H3_thin'])}; continuous curve: {h3(h['H3_continuous_layer'])}, "
        rf"{h['H3_continuous_layer']['refuted']} refuted; true weights: share of pairs at least 95\% "
        rf"{w['unweighted']['share_lower_ci_above_95']:.3f} $\to$ {w['weighted']['share_lower_ci_above_95']:.3f}, mean coverage "
        rf"{w['unweighted']['mean']:.3f} $\to$ {w['weighted']['mean']:.3f} & confirmed \\",
    ]
    a, b, c, d = h7["ns_fixed_observed"], h7["ns_free_observed"], h7["ns_fixed_true"], h7["ns_free_true"]
    rows.append(rf"Out-of-sample error of the deleted bonds: smoothed below Nelson--Siegel outside the family, at most 10\% "
                rf"above inside & outside the family: {a['outside_lower']} of {a['outside']} cells; inside: at most 10\% above in "
                rf"{a['family_within_10pct']} of {a['family']} ($\tau = 2$) and {b['family_within_10pct']} of {b['family']} (free $\tau$) "
                rf"against the observed prices, in {c['family_within_10pct']} and {d['family_within_10pct']} against the true ones "
                rf"& outside: confirmed; inside: refuted \\")
    a, b = h8["ns_fixed"], h8["ns_free"]
    rows.append(rf"Median shift of Nelson--Siegel below that of Tikhonov & {a['cells_lower']} of {a['cells']} cells for $\tau = 2$, "
                rf"{b['cells_lower']} of {b['cells']} for free $\tau$ & refuted \\")
    (OUT / "simulation_hypotheses.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")

    rows = []
    for truth, name in TRUTHS:
        cells = [r for r in e["by_cell"] if r["truth"] == truth]

        def med(key, estimator, sub=None):
            values = [r[key][estimator] if sub is None else r[key][sub][estimator] for r in cells]
            return np.median(values)

        shift = [med("median_shift_bp", est) for est in ("tikhonov", "ns_fixed", "ns_free")]
        ratios = [np.array([r["H7"][f"{est}_observed"]["ratio"] for r in cells]) for est in ("ns_fixed", "ns_free")]
        true = [np.array([r["H7"][f"{est}_true"]["ratio"] for r in cells]) for est in ("ns_fixed", "ns_free")]
        ratio_text = [f"{v.min():.2f}--{v.max():.2f}" for v in ratios]
        true_text = [f"{v.min():.2f}--{v.max():.2f}" for v in true]
        rows.append(f"{name} & {shift[0]:.2f} & {shift[1]:.2f} & {shift[2]:.2f} & "
                    + " & ".join(ratio_text + true_text) + r" \\")
    (OUT / "estimators.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")

    # outside the family, the parametric curve with a free decay parameter shifts more: in how many hump cells
    hump = [r for r in e["by_cell"] if r["truth"] == "hump"]
    more = sum(r["median_shift_bp"]["ns_free"] > r["median_shift_bp"]["tikhonov"] for r in hump)
    words = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight"}
    total = words.get(len(hump), len(hump))
    (OUT / "hump_cells.tex").write_text(f"{words.get(more, more)} of the {total} cells.\n", encoding="utf-8")


def leave_one_date_out():
    """Ranges of two statistics over the samples with one quarterly date left out at a time.

    `analyze_panel.py` computes them as point estimates after the panel had been examined; they are
    descriptive.  The snippets end with the full stop.
    """
    analysis = {market: load(PANEL / f"{market}_analysis.json") for market, _ in MARKETS}
    left_out = [analysis[m]["robustness_not_preregistered"]["leave_one_date_out"] for m, _ in MARKETS]
    dates = {len(analysis[m]["headline_dates"]) for m, _ in MARKETS}
    assert len(dates) == 1
    rho = " and ".join(f"${low:.3f}$ to ${high:.3f}$" for low, high in (x["difference_rho"] for x in left_out))
    coverage = " and ".join(f"{low:.3f} to {high:.3f}" for low, high in (x["coverage"] for x in left_out))
    (OUT / "rho_leave_one_out.tex").write_text(rho + ".\n", encoding="utf-8")
    (OUT / "coverage_leave_one_out.tex").write_text(
        f"The same descriptive check, leaving out any one of the {dates.pop()} dates at a time, keeps the "
        f"coverage within {coverage}.\n", encoding="utf-8")


def scale():
    """Sentences of Sect. 5.2 on the size of the shift in the simulation and on the bond count as
    a predictor of it.

    Both are descriptive.  The ranges run over the 50 cross-validated cells of the main design
    (full and thin design, five true curves, three noise levels); a value of a cell is the median
    over its replicates (`analyse_simulation.py`, `descriptive`) or the mean of the Spearman
    correlation over its replicates (`h3`).  The snippets end with the full stop.
    """
    h = load(SIM / "hypotheses.json")
    cells = [r for r in h["descriptive"] if r["cell"].endswith("loocv_knot")]
    assert len(cells) == 50

    def fmt(x):
        """Two significant digits below ten, three from ten: 7.3, 107, 0.17, 10.8."""
        return f"{x:.2g}" if abs(x) < 10 else f"{x:.3g}"

    def span(key):
        values = [r[key] for r in cells]
        return f"{fmt(min(values))} to {fmt(max(values))}"

    (OUT / "scale_cells.tex").write_text(
        f"Across the {len(cells)} cross-validated cells of the main design the median shift of the zero rate at "
        f"the midpoint of the shortest band is {span('shift_bp_band0')} basis points, in the other bands "
        f"{span('shift_bp_bands_1_9')} basis points. The information-loss factor of the shortest band is "
        f"{span('F_band0')}, that of the other bands {span('F_bands_1_9')}. The certificate exceeds the realised "
        f"shift by a factor of {span('ratio_cert_median')} (medians), and the median absolute cosine between the "
        f"predicted and the realised direction is {span('cos_abs_median')}.\n", encoding="utf-8")

    rows = h["H3"]["rows"]
    assert len(rows) == len(cells)
    ahead = sum(r["rho_n_b"] > r["rho_sqrtF"] for r in rows)
    closing = (f", the bond count ahead in every cell." if ahead == len(rows)
               else f", the bond count ahead in {ahead} of the {len(rows)} cells.")
    (OUT / "rho_bond_count.tex").write_text(
        f"over the {len(rows)} cells their mean Spearman correlations with the size of the shift are "
        f"${min(r['rho_sqrtF'] for r in rows):.2f}$ to ${max(r['rho_sqrtF'] for r in rows):.2f}$ and "
        f"${min(r['rho_n_b'] for r in rows):.2f}$ to ${max(r['rho_n_b'] for r in rows):.2f}$" + closing + "\n",
        encoding="utf-8")


def width_bands():
    """Clause of Sect. 6.2 on the band widths: the median shift of the bands other than the
    shortest over the 24 quarterly dates, in every design (`panel_width.py`).  Descriptive."""
    import pandas as pd
    words = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight",
             9: "nine", 10: "ten", 11: "eleven", 12: "twelve"}
    designs = []
    for market, _ in MARKETS:
        frame = pd.read_csv(PANEL / f"{market}_width.csv")
        frame["abs"] = frame["shift_bp"].abs()
        for width, part in frame.groupby("width"):
            medians = part.groupby(["band", "t_years"], sort=True)["abs"].median()
            assert medians.idxmax()[0] == medians.index[0][0]       # the shortest band shifts most
            designs.append((market, int(width), medians.iloc[1:]))
    standard = [medians for _, width, medians in designs if width <= 2]
    bound = np.ceil(10 * max(m.max() for m in standard)) / 10
    exceptions = [(market, width, medians.idxmax(), medians.max())
                  for market, width, medians in designs if medians.max() >= bound]
    assert len(exceptions) <= 1, exceptions
    clause = f"the median shift of the other bands stays below {bound:.1f} basis points"
    if exceptions:
        market, width, (start, years), value = exceptions[0]
        clause += (f" in every design but the {words[width]}-year one in {PHRASES[market][0]}, where the band "
                   f"$[{start:g}, {start + width:g})$, evaluated at {words[int(years)]} years, has a median of "
                   f"{value:.1f} basis points")
    (OUT / "width_bands.tex").write_text(clause + ",\n", encoding="utf-8")


def _num(x):
    """0.117, 49.7, $1.0 \\times 10^{9}$ or $-154$ (a minus sign needs math mode)."""
    if x == 0:
        return "0"
    if 0.01 <= abs(x) < 1000:
        return f"${x:.3g}$" if x < 0 else f"{x:.3g}"
    exponent = int(np.floor(np.log10(abs(x))))
    return f"${x / 10 ** exponent:.1f} \\times 10^{{{exponent}}}$"


def _range(values, sep="--"):
    low, high = float(np.min(values)), float(np.max(values))
    if low == high:
        return _num(low)
    return _num(low) + sep + _num(high) if low >= 0 else _num(low) + " to " + _num(high)


def _ratio_range(values):
    low, high = float(np.min(values)), float(np.max(values))
    return f"{low:.3f}" if low == high else f"{low:.3f}--{high:.3f}"


def episodes():
    """The three episodes of the panel with the diagnostics computed before the deletion."""
    import pandas as pd
    rows = []

    def day_row(label, frame):
        share = frame["plug_q"] / frame["shift_D"]
        rows.append(" & ".join([
            label, _range(frame["n_removed"]), _range(frame["lam"]), _range(frame["F"]), _range(frame["shift_bp"]),
            _range(100 * share) + "\\%", _ratio_range(frame["bound_ratio"])]) + r" \\")

    def with_edf(market):
        bands = pd.read_csv(PANEL / f"{market}_bands.csv", parse_dates=["date"])
        days = pd.read_csv(PANEL / f"{market}_days.csv", parse_dates=["date"])[["date", "edf"]]
        return bands.merge(days, on="date")

    de = with_edf("de")
    short = de[de["band"] == 0]
    for date, label in (("2021-06-03", "DE, 3 Jun 2021"), ("2021-06-07", "DE, 7 Jun 2021")):
        day_row(label, short[short["date"] == date])
    day_row("DE, Jun 2024", short[(short["date"] >= "2024-06-07") & (short["date"] <= "2024-06-14")])
    nl = with_edf("nl")
    episode = nl[(nl["band"] == 0) & (nl["date"] >= "2022-09-16") & (nl["date"] <= "2022-10-14")]
    day_row("NL, 8 days", episode[episode["lam"] < 1000])
    day_row("NL, 13 days", episode[episode["lam"] >= 1000])
    (OUT / "episodes.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")


def retuning():
    """Sentences of Sect. 6.2 on the two registered retuning statements and on the whole panel.

    The registered statements are evaluated on the quarterly cross-sections (`analyze_panel.py`,
    `panelstats.ph3`), with the registered standard "lower limit of the interval"; the whole
    panel is descriptive.  The numbers come from the analysis JSON and from the band tables.
    """
    sys.path.insert(0, str(ROOT / "code"))
    from curvedowndate import panelstats as ps

    share_needed = 0.75                      # panelstats.ph3: lower limit of the share of bands
    analysis = {market: load(PANEL / f"{market}_analysis.json") for market, _ in MARKETS}
    ph3 = [analysis[market]["PH3"] for market, _ in MARKETS]
    first = [p["share_bands_median_retune_below"] for p in ph3]
    second = [p["share_bands_q95_total_above"] for p in ph3]
    met = [f["lower"] >= share_needed for f in first]
    if all(met):
        lead = "confirmed in both markets"
    elif not any(met):
        lead = "not confirmed in either market"
    else:
        lead = "confirmed in " + " and ".join(PHRASES[market][0] for (market, _), ok in zip(MARKETS, met) if ok) + " only"
    if all(f["lower"] < share_needed for f in first):
        relation = "below"
    elif all(f["lower"] >= share_needed for f in first):
        relation = "at or above"
    else:
        relation = "against"
    spans, every = [], True
    for p, s in zip(ph3, second):
        values = [b["q95_abs_total_over_deletion"] for b in p["by_band"] if b["q95_abs_total_over_deletion"] is not None]
        spans.append(f"{min(values):.1f} to {max(values):.1f}")
        every &= round(s["estimate"] * p["bands"]) == p["bands"]
    (de, de_adjective), (nl, nl_adjective) = PHRASES["de"], PHRASES["nl"]
    sentence_1 = (
        f"The first statement is {lead}: the share of bands whose median ratio of the retuning effect to the deletion "
        f"effect is below {ps.RETUNE_MEDIAN_LIMIT:g} is {first[0]['estimate']:.2f} in {de} and "
        f"{first[1]['estimate']:.2f} in {nl}, and the lower limits of its bootstrap intervals are "
        f"{first[0]['lower']:.2f} and {first[1]['lower']:.2f}, {relation} the registered {share_needed:g}; the statistic "
        f"is a share over {ph3[0]['bands']} and {ph3[1]['bands']} bands, so that the bootstrap over dates takes few "
        f"distinct values.")
    tail = (f"the 95th percentile of the full shift relative to the shift at the unchanged parameter is {spans[0]} "
            f"across the {de_adjective} bands and {spans[1]} across the {nl_adjective} ones.")
    if every:
        sentence_2 = f"The second holds in every band: {tail}"
    else:
        counts = " and ".join(f"{round(s['estimate'] * p['bands'])} of {p['bands']} bands" for s, p in zip(second, ph3))
        sentence_2 = f"The second statement is met in {counts}: {tail}"
    (OUT / "retuning_registered.tex").write_text(sentence_1 + " " + sentence_2 + "\n", encoding="utf-8")

    import pandas as pd
    below, above, spans, sizes = [], [], [], []
    for market, _ in MARKETS:
        frame = pd.read_csv(PANEL / f"{market}_bands.csv")
        medians, quantiles = [], []
        for _, band in frame.groupby("band"):
            deletion = band["deletion_q"].abs()
            ratio = (band["retune_q"].abs() / deletion).replace([np.inf, -np.inf], np.nan).dropna()
            total = (band["total_q"].abs() / deletion).replace([np.inf, -np.inf], np.nan).dropna()
            medians.append(np.median(ratio) if len(ratio) else np.nan)
            quantiles.append(np.percentile(total, 95) if len(total) else np.nan)
        medians, quantiles = np.asarray(medians), np.asarray(quantiles)
        sizes.append(len(medians))
        below.append(int(np.sum(medians < ps.RETUNE_MEDIAN_LIMIT)))
        above.append(int(np.sum(quantiles > ps.TOTAL_Q95_LIMIT)))
        spans.append(f"{np.min(quantiles):.1f} to {np.max(quantiles):.1f}")
    opening = "Over the whole panel, which the registration did not cover, the median ratio of the retuning effect to the deletion effect is"
    if below == sizes and above == sizes:
        sentence = (f"{opening} below {ps.RETUNE_MEDIAN_LIMIT:g} in every band of both markets, and the same 95th "
                    f"percentile of the full shift exceeds one in every band: {spans[0]} in {de} and {spans[1]} in {nl}.")
    else:
        counts = " and ".join(f"{b} of {n} bands in {name}" for b, n, (_, name) in zip(below, sizes, MARKETS))
        sentence = (f"{opening} below {ps.RETUNE_MEDIAN_LIMIT:g} in {counts}; the 95th percentile of the full shift exceeds "
                    f"one in " + " and ".join(f"{a} of {n}" for a, n in zip(above, sizes))
                    + f" bands, with ranges over bands of {spans[0]} in {de} and {spans[1]} in {nl}.")
    (OUT / "retuning_panel.tex").write_text(sentence + "\n", encoding="utf-8")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    panel()
    simulation()
    episodes()
    retuning()
    leave_one_date_out()
    scale()
    width_bands()
    print("tables written to", OUT)


if __name__ == "__main__":
    main()
