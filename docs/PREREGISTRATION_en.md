# Registration of the hypotheses: English rendering

This file is an English rendering, made on 13 December 2026, of two documents that were written in
Russian before the corresponding computations: `PREREGISTRATION_MC.md` (Monte Carlo study) and
decisions D14–D19 of `DECISIONS.md` (panel study). The Russian originals accompany it and are the
reference; dates and the change log are those of the originals, and identifiers such as `H3` or
`L-E9` are kept as they are.

The repository was committed in phases. The first commit that contains the registration of the
Monte Carlo study (4 December 2026, 16:42) also contains the scripts and the results of the main
run, and the first commit that contains decisions D14–D19 (4 December 2026, 22:27) also contains
the panel results. The order of events — registration, run, evaluation — is therefore documented
by the dated entries of the originals and not by the times of the commits. No public registry is
involved.

The outcomes are recorded in `MC_RESULTS.md` and `PANEL_RESULTS.md` (Russian).

## Part 1. Monte Carlo study: design and registration (`PREREGISTRATION_MC.md`)

### Design and registration

Version 1 — written on 4 December 2026 **before** the first run of the main design. It refers to
`THEORY.md` of 4 December 2026 (Lemma 0, Theorems 1–2, Propositions 3, 5, 7). Changes made after the
runs had begun are entered only as a separate dated entry at the end of the file, with the reason.

### What had been seen before the registration

- 30 real scenarios of October 2026 (`legacy_analysis.json`): Spearman's ρ between the absolute
  plug-in bias and the absolute shift 0.49, between `F` and the absolute shift 0.08; Pearson's
  correlation 0.84 and 0.73.
- A sanity check: 400 replicates on the design of 19 October 2026 with the truth equal to the
  fit; the mean shift agreed with the bias formula within one standard deviation.

These observations motivate H3 and do not enter the evaluations below.

### Questions

- Q1. How large is each of the two parts of the shift (regularisation bias and noise), and what
  determines their ratio?
- Q2. What predicts the size of the shift better: the information-loss factor `F`, the number of
  bonds in the band, or the plug-in predictor computed from the residuals of the full fit?
- Q3. Can a bound on the shift with a stated coverage be given **before** the residuals of the
  deleted band are observed?
- Q4. How much does the retuning of λ after the deletion change the full shift?
- Q5. Are the conclusions robust to heteroscedasticity, heavy tails and a thin market?
- Q6. Comparison of estimators: which of them changes less when a band is lost and which estimates
  the prices of the missing bonds better?

### Unit of replication and structure

The unit is one simulated cross-section of the market (one realisation of the noise on a given
design). Within a cross-section all non-empty annual bands `[k, k+1)`, `k = 0..9`, are deleted in
turn: a repeated-measures plan with the band as the within-subject factor and the cross-section
as the block. Replicates are independent; statistics are built at the level of cross-sections.

### Factors (full factorial)

| Factor | Levels |
|---|---|
| Truth `T` | `nss_normal`, `nss_flat`, `nss_inverted` (Nelson–Siegel–Svensson, τ = 2); `hump` (NSS plus a Gaussian hump, outside the NSS family); `empirical` (a smoothed estimate on the data of 19 October 2026) |
| Noise `N` | `gauss02`, `gauss05`, `gauss10`: homoscedastic, σ = 0.02 / 0.05 / 0.10 price points per 100 of nominal; `hetero`: σ_i = σ₀·sqrt((1 + D_i/4)/c), D_i the duration, c chosen so that the root mean square of the σ_i equals σ₀ = 0.05; `t05`: Student with 5 degrees of freedom, scaled to σ = 0.05 |
| Design `D` | `full`: 43 bonds, cash flows for settlement on 21 October 2026; `thin`: 13 of the bonds are removed at random (30 remain), bands may be empty or consist of one bond |
| Mode of λ | `loocv`: λ is chosen by LOO on the full sample of each replicate; `oracle`: λ is fixed at the value that minimises the true mean-square error of the knots (it depends on the cell only) |

In total 5 × 5 × 2 × 2 = 100 cells with `R = 2000` replicates each (seed: `20261204` plus the
number of the cell; the order of the run is fixed by the list of cells).

**Truth.** The curve shapes `y(t)` are continuous, but in the main factorial the true discount
factor is piecewise linear on the same half-yearly knots as the estimator: the pricing model is
exact and the identities under test hold without an allowance for misspecification. A separate
**misspecification layer** (5 cells: each truth × `gauss05` × `full` × `loocv`, `R = 2000`): prices
are computed from the continuous curve `D(t) = exp(−y(t)·t)`; the interpolation error of the model
enters the prices as a fixed component. In this layer H1 and H2 do not apply (the true `d*` at the
knots is not defined); H3 and H3′ are evaluated in their plug-in versions.

### Quantities per scenario (cross-section × band; the functional is the knot in the middle of the band)

`F`, `sqrt(F²−1)`, `η_B`, `n_b`; the shift `q'δ` in units of the discount factor and in basis points
of the yield, and its maximum over all knots; the two parts of the shift `q'δ_bias` (true) and
`q'δ_noise`; the plug-in predictor `q'δ̂_bias`; the noise estimate `σ̂` and the bound
`σ̂‖q‖·sqrt(F²−1)`; the cosine; the certificate and its ratio to the shift; the out-of-sample error
of the prices of the deleted bonds `‖z_B − U d_-‖/sqrt(n_b)`; the retuned λ′ (LOO on the reduced
sample); the full shift with retuning and its decomposition.

### Hypotheses

Estimates are made by cell; pooling uses the cell as a fixed effect; confidence intervals are
computed over independent replicates (`sd/√R`), for shares by a bootstrap over replicates. All
results are reported, including those that did not hold.

- **H1 (identity of the bias part).** For every pair (cell, band) `|mean(q'δ) − q'δ_bias| ≤ 3·SE`.
  Expected to hold by construction; a violation means an error of the implementation or of the
  statement.
- **H2 (variance bound).** For every pair (cell, band) the sample variance of `q'δ_noise` does not
  exceed `σ²v(q)(F_B²−1)`, with an allowance for the Monte Carlo error (3 SE). Expected to hold;
  in addition the ratio "variance / bound" is described.
- **H3 (predictive power — the central statement).** Within each cross-section the Spearman rank
  correlation between a candidate and `|q'δ|` (in basis points) is computed over bands.
  Confirmation: the mean over replicates of `ρ(q'δ̂_bias) − ρ(sqrt(F²−1))` is positive, with a 95%
  interval that does not contain zero, in at least 75% of the cells of the `loocv` mode; in the
  remaining cells the result is reported explicitly. Refutation: the difference is ≤ 0 with an
  interval without zero in more than 25% of the cells. Secondary candidates: `n_b`, `η_B`, and the
  combined predictor `|q'δ̂_bias| + 1.96·σ̂‖q‖·sqrt(F²−1)`.
- **H3′ (a priori bound; Q3).** `|q'δ| ≤ |q'δ_bias| + z·σ‖q‖·sqrt(F²−1)` (the "oracle" bound:
  true bias part and true σ) has coverage of at least 95% at `z = 1.96` in every pair (cell, band),
  with an allowance for the Monte Carlo error. The plug-in version (`q'δ̂_bias`, `σ̂`) is
  descriptive: its coverage and the dependence of the coverage on σ.
- **H4 (ratio of the two parts; Q1).** In the `oracle` mode (λ fixed) the ratio of the
  root-mean-square parts `RMS(q'δ_bias)/RMS(q'δ_noise)` is proportional to the curvature of the
  truth `‖L d*‖` and inversely proportional to σ: slope 1 against `‖L d*‖/σ` on a double
  logarithmic scale (the interval of the slope contains 1). In the `loocv` mode a directed
  statement: the rank correlation of the bias share `E(q'δ_bias)²/E(q'δ)²` with the level of σ is
  positive, with an interval without zero.
- **H5 (retuning; Q4).** In the `loocv` mode: (i) the interquartile range of `λ′/λ` is wider than
  `[0.5; 2]` in at least half of the cells; (ii) the median of the ratio of the absolute retuning
  effect to the absolute deletion effect (for the functional) is above 0.1 in at least 75% of the
  cells. Descriptive: the ratio of the full shift to the shift at fixed λ.
- **H6 (robustness; Q5).** The conclusions of H3 persist (the same criterion) in the cells
  `hetero`, `t05` and `thin`. For `hetero` in addition: the weighted variant with the true weights
  gives a coverage of H3′ that is not worse than that of the unweighted variant.

### Stage B: comparison of estimators (Q6)

A separate run: mode `loocv`, `R = 400`, design `full`. Estimators: Tikhonov with LOO; NSS with
τ = 2; NSS with a free τ (nonlinear least squares). For each: the shift of the curve in basis points
under the deletion of a band (with the estimator's own retuning) and the out-of-sample error of the
prices of the deleted bonds.

- **H7.** For the truths `hump` and `empirical` the median out-of-sample error of the deleted bonds
  is lower for Tikhonov than for NSS; for the truths of the NSS family it is not more than 10%
  higher, or it is lower.
- **H8.** The median shift of the curve (median over bands) is lower for NSS than for Tikhonov in
  all cells: the rigidity of the parametric family limits the sensitivity to the loss of a band.
  Descriptive: the relation between the size of the shift and the out-of-sample error.

### Power

H3: paired differences of rank correlations over cross-sections; with 10 bands the standard
deviation of the difference does conservatively not exceed 1, whence `SE ≤ 1/√2000 ≈ 0.022`; a
difference of at least 0.065 is detected at the 5% level with a power of 80%. H3′: with `R = 2000`
the standard error of a share is at most 0.011. Stage B: `SE ≤ 0.05` for medians over 400
replicates — only large effects.

### Analysis

Scripts `code/scripts/run_simulation.py` (stage A), `run_estimators.py` (stage B),
`analyse_simulation.py`. Raw sums by cell are in `simulation/`; tables and figures in
`data/processed/simulation/`. All hypotheses are evaluated by a script; the result is written in a
machine-readable form (`hypotheses.json`) together with the numbers.

### Change log

- **4 December 2026, before the main run.** (1) In the main factorial the truth is given at the
  knots; the continuous curve is moved to a separate robustness layer (see "Truth"). (2) Grid of LOO
  candidates in the simulation: 0 and `logspace(−2, 7, 91)` (step 0.1 decade); grid of the oracle
  λ: `logspace(0, 7, 141)`. (3) A check of the pipeline on one replicate of each mode (errors of
  implementation corrected, hypotheses not evaluated) showed that LOO can choose a very small λ
  with an almost interpolating fit; therefore descriptive summaries are given by medians and
  trimmed means alongside means. The hypotheses H1–H8 were not changed.
- **4 December 2026, during the main run, before any evaluation.** A clarification to H4 (without
  a change of the formulation): in the `oracle` mode λ depends on the cell, and the direction of
  the vector `L d*` on the truth, so the proportionality of the ratio of the parts to `‖L d*‖/σ`
  is expected to hold only approximately. The test is given as written; any outcome is commented
  on and not reformulated afterwards.
- **4 December 2026, after the run and the evaluation.** Run: 100 + 5 cells, 2000 replicates. The
  evaluation was done by the recorded criteria; the results are in `MC_RESULTS.md`. The first
  version of the evaluation script contained errors (parsing of the cell names with shifted fields,
  indexing, overlap of names); its conclusions were discarded and the results of the corrected
  script were accepted. The hypotheses were not changed.

- **5 December 2026, before the runs of the weighted variant and stage B.** Clarification of the
  statistics of the analysis; the formulations of H6, H7 and H8 do not change.
  (1) Seeds: cell `i` uses `SeedSequence([20261204, i])`, the replicates its `.spawn(R)`; for
  stage B 10 000 is added to the second element, so the replicates of stage B do not coincide with
  those of stage A.
  (2) Weighted variant (H6): 20 cells `(truth × design × mode)` of the noise `hetero`,
  `R = 2000`, the same seeds as in stage A, pairs over replicates; weights are the true standard
  deviations of the noise (`A/sd_i`, `z/sd_i`, Proposition 5), after the weighting σ = 1. The
  statistics are those of H3′ for the plug-in bound: the share of pairs (cell, band) in which the
  lower bound of the 95% interval of the coverage is at least 0.95; mean and minimum coverage over
  pairs. The conclusion "not worse": the shares of both variants (weighted and unweighted) are
  compared, and the weighted variant is not worse if its share is not smaller and its mean coverage
  is not smaller. In addition: paired differences of the coverage over pairs with intervals
  (`sd/√n` of the indicators of the difference) and the number of pairs with a significantly better
  and with a significantly worse coverage. The oracle bound is given as descriptive.
  (3) Stage B: 25 cells (5 truths × 5 noises), full design, mode `loocv`, `R = 400`. NSS is the
  three-parameter Nelson–Siegel family (as in the code of stage A; in the table of factors it is
  called "Nelson–Siegel–Svensson", the Svensson component is not used); the grid of τ for a free τ
  has 45 values from 0.32 to 50 years with a Brent refinement. The main variant of Tikhonov
  retunes λ by LOO on the retained bonds; the variant with a fixed λ is secondary. The statistic
  of H7 in a cell is the ratio of the medians of the out-of-sample error of the deleted bonds over
  all pairs (replicate, band), `med(Tikhonov)/med(NSS)`, separately for NSS with τ = 2 and with a
  free τ; "lower" means a ratio below 1, "not more than 10% higher" a ratio of at most 1.10. The
  statistic of H8 in a cell: for each band the median over replicates of the absolute shift in
  basis points, then the median over bands; H8 holds in a cell if this is smaller for NSS than for
  Tikhonov; the conclusion is drawn from the number of cells out of 25. Intervals (bootstrap over
  replicates, 2000 repetitions, seed 20261205, paired for the ratio of medians) describe the
  stability; the conclusion is drawn from the point estimates. Descriptive: a table by bands and
  the Spearman rank correlation between the absolute shift and the out-of-sample error over pairs
  (replicate, band) within each estimator.
  (4) What had been seen before this entry: one replicate of the cell `nss_normal × gauss05` of
  stage B was run to check that the values are finite and how long the run takes (in one
  cross-section the shift is 3.3 basis points for Tikhonov against 0.13 for NSS, the out-of-sample
  error 0.071 against 0.040). The hypotheses were neither evaluated nor changed.
  (5) 5 December 2026, after the first run of stage B, before any evaluation: descriptive columns
  were added to the data of stage B — the same out-of-sample error of the prices of the deleted
  bonds against the true prices (without noise) and the in-sample error against the true prices;
  stage B was rerun with the same seeds. H7 remains by the error against the observed prices, as
  written; the variant without noise is given as secondary. No conclusion was drawn from the
  first run.
  (6) Names of the scripts: stage B and the weighted variant are started by the commands
  `python code/scripts/run_simulation.py --stage estimators` and `--stage weighted` (there is no
  separate `run_estimators.py`); the evaluation is `python code/scripts/analyse_estimators.py` and
  `python code/scripts/analyse_weighted.py`.
  (7) The evaluation was done on 5 December 2026 by the recorded criteria; the results are in
  `MC_RESULTS.md`. The hypotheses were not changed.

## Part 2. Panel study: decisions D14–D19 (`DECISIONS.md`)

All decisions carry the date 4 December 2026. D18 and D19 were entered after a first computation of
the panels, as they say themselves; D14–D17 before it.

| Decision | Date | Content |
|---|---|---|
| D14 | 4 December 2026 | **Panel diagnostics:** grid (0.5; 21) and λ by LOOCV as in the snapshot; bands `[k, k+1)`, `k = 0..9`; shift in the middle of the band, `t = k + 0.5`. Sensitivity to the width `h ∈ {0.5; 1; 2}` on the quarterly dates, descriptive. |
| D15 | 4 December 2026 | **Panel statistics:** cluster bootstrap over dates (24 quarterly dates, 5000 repetitions, seed 20261205), percentile 95% intervals; correlations within a date (between bands) and within a band (between dates) separately. The scenarios of one date are dependent. |
| D16 | 4 December 2026 | **Panel hypotheses.** PH1: within dates the plug-in predictor ranks the absolute shift better than `sqrt(F²−1)` (mean difference of ρ > 0, interval without zero). PH2: the a priori bound `\|plug\| + 1.96·σ̂·sqrt(v·(F²−1))` covers the realised shift in at least 95% of the band-days (by the lower bound of the interval). PH3: the median of the ratio \|retuning\|/\|deletion\| is below 0.25 in at least 75% of the bands, and the 95th percentile of \|full shift\|/\|deletion\| is above 1 in at least half of the bands (a repetition of an earlier Monte Carlo observation on market data). The analysis of episodes and the path of λ are descriptive, without causal formulations. |
| D17 | 4 December 2026 | **Netherlands:** daily fixings of the DSTA (MTS), conventional DSL (without the "green" loans, by the list of the DSTA), time to settlement in (0; 10.5] years, two-year bands `[k, k+2)`, `k = 0, 2, 4, 6, 8`, shift at the knots 1, 3, 5, 7 and 9 years; the same grid, penalty and rule for λ as in Germany. The published yield of the DSTA is the criterion of the check. |
| D18 | 4 December 2026 | **Clarification of the conventions of the source** (entered after the first computation of the panels; it does not affect the selection of bonds or the curves — the curve is built from prices, and the selection is made with a tolerance of 0.03). (a) For coupon bonds of the Bundesbank with one payment left, the published yield discounts that payment at a simple rate until 26 July 2024 and with annual compounding (ICMA) from 29 July 2024; at the rates of 2021–22 the two formulas cannot be told apart (a difference of at most 0.0007 of price). (b) Discount papers: the exact rule of the source was not identified (no formulas are published). The rule of the package — the better of "simple ACT/365" and "compound ISDA ACT/ACT" — reproduces the price within 0.03 in all 39 093 quotes; within the precision of the publication, simple ACT/365 works for short papers until July 2024, compound ACT/365 from August 2024, and ISDA ACT/ACT for the long ones. No effect on the selection: the tolerance is 0.03. (c) The DSTA publishes yields with 3–4 decimals in percent; the yield–price discrepancy grows with duration (median 0.001 of price up to 10.5 years, 0.0025–0.003 at 15–40 years); the convention is the same, ICMA with the coupon accrued on ACT/ACT (ACT/365 and 30/360 are worse). |
| D19 | 4 December 2026 | **Threshold for a day.** A date of computation is confirmed if the published yield and the price agree for at least 60% of the coupon bonds of the working range (at most 10.5 years) for which the full price of the source is accrued on a regular calendar (issues in their first coupon period are not counted); the tolerance equals the precision of the publication of the source: 0.0015 of price for the Bundesbank, 0.01 for the DSTA. A day with fewer than 10 selected bonds has no cross-section. Entered after a first version of the panels had been looked at and after preliminary results of PH1–PH3; all 24 quarterly dates are confirmed in both versions, so the headline results do not depend on the change. In the first version the threshold was computed over all coupon bonds with a tolerance of 0.0015: in the Netherlands this removed 195 days because of the precision of the publication, and in Germany it masked a contradiction of 30 April 2025 (the yields indicate settlement on 2 May, the rule gives 5 May). After the clarification, in every confirmed German day all such bonds agree. |

## Where the panel hypotheses are evaluated

The registered text names no dates for the evaluation of PH3. Decision D15 fixes the panel
statistics on the 24 quarterly dates, and the analysis script committed with the decisions
(`code/scripts/analyze_panel.py`) evaluates PH1–PH3 there: a cluster bootstrap over the dates.
PH3 is therefore a statement about 24 band-days per band; its statistic is a share over ten and
five bands, which is why the bootstrap takes few distinct values. On the whole panel the same
quantities are descriptive only: the median ratio of the retuning effect to the deletion effect is
below 0.25 in every band of both markets, and the band-wise 95th percentile of the ratio of the full
shift to the deletion effect is 2.0–16.1 in Germany and 2.2–5.9 in the Netherlands (recorded as
decision D22 of 2026-12-20, after the technical review of the manuscript had found the basis of the
evaluation missing in the text).

## Outcomes

The outcomes of all hypotheses, including those that were refuted, are in `MC_RESULTS.md`
(H1–H8 with H3′, the weighted variant of H6) and in `PANEL_RESULTS.md` (PH1–PH3: PH1 and PH2
supported, PH3 not supported in its registered form because the bootstrap over ten and five bands
is too coarse to set an interval).
