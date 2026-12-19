"""Run the Monte Carlo design (docs/PREREGISTRATION_MC.md), one .npz per cell.

    python code/scripts/run_simulation.py --stage main|continuous|weighted|estimators
                                          [--replicates N] [--processes 20] [--only NAME]

Stages `main` and `continuous` form stage A.  `weighted` reruns the heteroscedastic cells
with the true weights, on the replicates of stage A.  `estimators` is stage B: the
Nelson-Siegel curves against the Tikhonov estimator on the same replicates.
"""
import argparse
import os
import sys
import time
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

import numpy as np  # noqa: E402

from curvedowndate import simulation as sim  # noqa: E402

OUT = {"main": ROOT / "simulation" / "stageA" / "main",
       "continuous": ROOT / "simulation" / "stageA" / "continuous",
       "weighted": ROOT / "simulation" / "weighted_hetero",
       "estimators": ROOT / "simulation" / "stageB"}
DEFAULT_REPLICATES = {"main": sim.N_REPLICATES, "continuous": sim.N_REPLICATES,
                      "weighted": sim.N_REPLICATES, "estimators": sim.N_REPLICATES_B}
_SETUPS = {}


def _setup(truth):
    if truth not in _SETUPS:
        _SETUPS[truth] = sim.CellSetup(truth)
    return _SETUPS[truth]


def stage_cells(stage):
    """[(index, cell)] of a stage; the index fixes the seeds of the replicates."""
    if stage == "weighted":
        return [(i, c) for i, c in enumerate(sim.cells("main")) if c[1] == "hetero"]
    if stage == "estimators":
        return list(enumerate(sim.cells_stage_b()))
    return list(enumerate(sim.cells(stage)))


def run_cell(job):
    index, cell, stage, replicates = job
    seed = sim.SEED + (sim.STAGE_B_SEED_OFFSET if stage == "estimators" else 0)
    children = np.random.SeedSequence([seed, index]).spawn(replicates)
    rngs = [np.random.default_rng(child) for child in children]
    if stage == "estimators":
        setup = _setup(cell[0])
        out = {name: np.empty((replicates, len(sim.BANDS), len(sim.STAGE_B_COLUMNS))) for name in sim.ESTIMATORS}
        for r, rng in enumerate(rngs):
            result = sim.run_estimator_replicate(setup, cell[1], rng)
            for name in sim.ESTIMATORS:
                out[name][r] = result[name]
        out.update(columns=np.array(sim.STAGE_B_COLUMNS), cell=np.array(sim.cell_name(cell)),
                   seed=np.array(seed), index=np.array(index))
        return index, cell, out
    truth, noise, design, mode, pricing = cell
    setup = _setup(truth)
    weighting = "true" if stage == "weighted" else "none"
    bands = np.empty((replicates, len(sim.BANDS), len(sim.COLUMNS)))
    reps = np.empty((replicates, len(sim.REPLICATE_COLUMNS)))
    for r, rng in enumerate(rngs):
        bands[r], reps[r] = sim.run_replicate(setup, noise, design, mode, rng, pricing, weighting)
    return index, cell, {"bands": bands, "reps": reps, "columns": np.array(sim.COLUMNS),
                         "replicate_columns": np.array(sim.REPLICATE_COLUMNS),
                         "cell": np.array(sim.cell_name(cell)), "seed": np.array(seed), "index": np.array(index)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", default="main", choices=sorted(OUT))
    parser.add_argument("--replicates", type=int, default=None)
    parser.add_argument("--processes", type=int, default=max(1, (os.cpu_count() or 2) - 4))
    parser.add_argument("--only", default=None, help="substring restricting the cell names")
    opts = parser.parse_args()
    replicates = opts.replicates or DEFAULT_REPLICATES[opts.stage]
    jobs = [(i, c, opts.stage, replicates) for i, c in stage_cells(opts.stage)
            if opts.only is None or opts.only in sim.cell_name(c)]
    opts_stage_dir = OUT[opts.stage]
    opts_stage_dir.mkdir(parents=True, exist_ok=True)
    print(f"{opts.stage}: {len(jobs)} cells x {replicates} replicates on {opts.processes} processes", flush=True)
    started = time.time()
    import multiprocessing as mp
    with mp.Pool(opts.processes) as pool:
        for done, (index, cell, arrays) in enumerate(pool.imap_unordered(run_cell, jobs), 1):
            np.savez_compressed(opts_stage_dir / f"{sim.cell_name(cell)}.npz", **arrays)
            print(f"[{done}/{len(jobs)}] {sim.cell_name(cell)}  ({time.time() - started:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
