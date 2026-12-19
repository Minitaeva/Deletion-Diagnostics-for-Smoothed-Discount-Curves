"""The simulation engine must reproduce, on small runs, the identities it is built on."""
import numpy as np
import pytest
from numpy.testing import assert_allclose

from curvedowndate import simulation as sim


def idx(name):
    return sim.COLUMNS.index(name)


@pytest.mark.parametrize("truth", sim.TRUTHS)
def test_truths_are_admissible(truth):
    s = sim.CellSetup(truth)
    assert (np.diff(s.d_star) < 0).all()
    assert 0.5 < s.d_star.min() <= s.d_star.max() < 1.0
    assert s.curvature > 0
    assert (s.durations > 0).all()
    sd = sim.noise_draw("hetero", s.durations, np.random.default_rng(0))[1]
    order = np.argsort(s.durations)
    assert (np.diff(sd[order]) > 0).all()  # the heteroscedastic level grows with duration


@pytest.mark.parametrize("kind, rms, excess_kurtosis", [
    ("gauss02", 0.02, 0.0), ("gauss05", 0.05, 0.0), ("gauss10", 0.10, 0.0),
    ("hetero", 0.05, None), ("t05", 0.05, "heavy"),
])
def test_noise_calibration(kind, rms, excess_kurtosis):
    durations = sim.CellSetup("nss_normal").durations
    draws = np.stack([sim.noise_draw(kind, durations, np.random.default_rng(k))[0] for k in range(3000)])
    sd = sim.noise_draw(kind, durations, np.random.default_rng(0))[1]
    assert np.sqrt(np.mean(sd ** 2)) == pytest.approx(rms, rel=1e-12)
    assert draws.std() == pytest.approx(rms, rel=0.02)
    excess = ((draws - draws.mean()) ** 4).mean() / draws.var() ** 2 - 3
    if excess_kurtosis == "heavy":
        assert excess > 2  # t(5) has excess kurtosis 6, but its sample estimate is unstable
    elif excess_kurtosis is not None:
        assert excess == pytest.approx(excess_kurtosis, abs=0.1)


@pytest.mark.parametrize("noise", ["gauss05", "hetero", "t05"])
def test_mean_shift_equals_bias_formula(noise):
    # guards the target convention y - b: a wrong target shows up as a systematic shift
    setup = sim.CellSetup("hump")
    children = np.random.SeedSequence([1, 2, 3]).spawn(600)
    runs = [sim.run_replicate(setup, noise, "full", "oracle", np.random.default_rng(c)) for c in children]
    out = np.stack([r[0] for r in runs])
    shift, bias = out[:, :, idx("shift_q")], out[:, :, idx("bias_true_q")]
    assert np.isfinite(shift).all()
    statistic = (shift.mean(0) - bias.mean(0)) / (shift.std(0, ddof=1) / np.sqrt(len(out)))
    assert np.abs(statistic).max() < 4
    lam = np.array([r[1][0] for r in runs])
    assert np.ptp(lam) == 0  # full design: the oracle value does not depend on the replicate
    if noise == "gauss05":
        assert (out[:, :, idx("noise_var_true")] <= out[:, :, idx("var_bound")] + 1e-18).all()


def test_thin_design_leaves_gaps():
    setup = sim.CellSetup("nss_flat")
    rng = np.random.default_rng(5)
    empty = 0
    for _ in range(200):
        out, rep = sim.run_replicate(setup, "gauss05", "thin", "loocv", rng)
        assert rep[4] == sim.N_THIN
        empty += int(np.isnan(out[:, idx("n_b")]).sum())
    assert empty > 0


@pytest.mark.parametrize("noise", ["gauss05", "hetero"])
def test_weighted_analysis_whitens_the_errors(noise):
    setup = sim.CellSetup("nss_normal")
    out, rep = sim.run_replicate(setup, noise, "full", "loocv", np.random.default_rng(11), weighting="true")
    assert 0.8 < rep[1] < 1.2  # sigma hat of the whitened residuals
    assert np.isfinite(out).all()
    assert (out[:, idx("noise_var_true")] <= out[:, idx("var_bound")] + 1e-15).all()
    with pytest.raises(ValueError):
        sim.run_replicate(setup, noise, "full", "loocv", np.random.default_rng(11), weighting="unknown")


def test_weighted_analysis_of_homoscedastic_noise_is_the_same_estimator():
    # Proposition 5 with a constant sd: the weighted problem is the unweighted one with
    # lambda * sd^2, so both selections agree whenever that value is on the common grid
    setup, sigma = sim.CellSetup("nss_flat"), sim.GAUSS_SIGMA["gauss10"]
    interior = 0
    for seed in range(20):
        plain, rep_plain = sim.run_replicate(setup, "gauss10", "full", "loocv", np.random.default_rng(seed))
        weighted, rep_weighted = sim.run_replicate(setup, "gauss10", "full", "loocv", np.random.default_rng(seed),
                                                   weighting="true")
        lam = rep_plain[0]
        inside = lam == 0 or 1e-2 <= lam / sigma ** 2 <= 1e7
        interior += inside
        if not inside:
            continue
        assert rep_weighted[0] == pytest.approx(lam / sigma ** 2, rel=1e-9)
        for name in ("F", "eta", "shift_q", "shift_bp_node", "noise_q", "bias_true_q", "norm_shift",
                     "plug_q"):  # the plug-in predictor is C A'e: both factors scale by sigma^2
            assert_allclose(weighted[:, idx(name)], plain[:, idx(name)], rtol=1e-7, atol=1e-14)
        assert_allclose(weighted[:, idx("v_q")], plain[:, idx("v_q")] * sigma ** 2, rtol=1e-7, atol=1e-16)
        assert rep_weighted[2] == pytest.approx(rep_plain[2], rel=1e-9)  # effective degrees of freedom
        assert rep_weighted[1] == pytest.approx(rep_plain[1] / sigma, rel=1e-9)
    assert interior >= 2


def test_pairing_guard_sees_a_shift_of_the_replicates():
    # the thin design draws its bonds per replicate, so two runs are paired through the numbers
    # of deleted bonds, not through the constant size of the cross-section
    import importlib.util
    from pathlib import Path
    script = Path(__file__).resolve().parents[1] / "scripts" / "analyse_weighted.py"
    spec = importlib.util.spec_from_file_location("analyse_weighted", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    rng = np.random.default_rng(5)
    setup = sim.CellSetup("nss_flat")
    runs = [sim.run_replicate(setup, "gauss05", "thin", "loocv", rng)[0] for _ in range(40)]

    def cell(order):
        return {"bands": np.stack([runs[i] for i in order]), "columns": list(sim.COLUMNS)}

    order = list(range(len(runs)))
    assert module.same_replicates(cell(order), cell(order))
    for i in range(len(runs) - 1):
        if np.array_equal(runs[i][:, idx("n_b")], runs[i + 1][:, idx("n_b")], equal_nan=True):
            continue
        shifted = order[:i] + [i + 1, i] + order[i + 2:]
        assert not module.same_replicates(cell(order), cell(shifted))
        break
    else:
        pytest.skip("no two neighbouring replicates differ in the numbers of deleted bonds")
