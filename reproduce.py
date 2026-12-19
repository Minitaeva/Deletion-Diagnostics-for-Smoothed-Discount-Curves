#!/usr/bin/env python3
"""One-command reproducibility driver (`make` is not available on every machine).

    python reproduce.py test        the test suite
    python reproduce.py check       SHA-256 of the raw input files against the recorded lists
    python reproduce.py fetch       download the raw input files (network)
    python reproduce.py data        raw files -> table of quotes, table of fixings
    python reproduce.py panel       daily diagnostics of both panels, band widths, hypotheses
    python reproduce.py simulation  Monte Carlo: stages A and B and the weighted variant (hours)
    python reproduce.py analysis    evaluation of the Monte Carlo
    python reproduce.py legacy      the October-2026 tables against the frozen ones, and the leads
    python reproduce.py tables      bodies of the tables of the manuscript
    python reproduce.py figures     figures of the manuscript
    python reproduce.py paper       paper/main.tex and paper/main.pdf
    python reproduce.py all         everything, in the order of the dependencies (fetch excepted)
    python reproduce.py quick       everything but the simulation, from the stored replicates

Every stage overwrites what the previous run left in data/processed, simulation, paper/tables,
paper/figures and paper.  The paper stage needs the sources of the manuscript; where they are not
included (the public repository) it says so and is skipped.  `fetch` keeps the monthly files that are on disk with the recorded hash;
the Dutch file is downloaded again and its manifest is replaced by the record of that download, so
compare the two hashes: the paper uses the file named in the committed manifest.  The panel and the
simulation stages take cpu_count() - 4 worker processes unless REPRODUCE_PROCESSES is set.
"""
import hashlib
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCRIPTS = ROOT / "code" / "scripts"
RAW = ROOT / "data" / "raw"
sys.path.insert(0, str(ROOT / "code"))          # the legacy stage imports the package here
MONTHS = ("2021-01", "2026-11")
MARKETS = ("de", "nl")
STAGES = ("main", "continuous", "weighted", "estimators")


def run(*arguments):
    subprocess.run(arguments, cwd=ROOT, check=True)


def script(name, *arguments):
    run(sys.executable, str(SCRIPTS / name), *arguments)


def workers():
    """--processes N when REPRODUCE_PROCESSES is set; the default of the script otherwise."""
    return ["--processes", os.environ["REPRODUCE_PROCESSES"]] if "REPRODUCE_PROCESSES" in os.environ else []


def test():
    run(sys.executable, "-m", "pytest")


def check():
    """The raw input files against data/raw/*/SHA256SUMS; a missing or altered file is reported."""
    expected = []
    for sums in sorted(RAW.glob("*/SHA256SUMS")):
        for line in sums.read_text(encoding="utf-8").splitlines():
            if line.strip():
                digest, name = line.split(None, 1)
                expected.append((sums.parent / name.strip(), digest))
    bad = []
    for path, digest in expected:
        actual = hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None
        if actual != digest:
            bad.append((path, "missing" if actual is None else "altered"))
    for path, why in bad:
        print(f"  {why}: {path.relative_to(ROOT).as_posix()}")
    print(f"raw input files as recorded: {len(expected) - len(bad)} of {len(expected)}")
    if bad:
        sys.exit("raw input files are missing or altered; `python reproduce.py fetch` downloads them")


def fetch():
    script("fetch_bundesbank.py", "--start", MONTHS[0], "--end", MONTHS[1])
    script("fetch_dsta.py")


def data():
    script("build_quotes.py")
    script("build_fixings.py")


def panel():
    for market in MARKETS:
        script("run_panel.py", "--market", market, *workers())
    for market in MARKETS:
        script("panel_width.py", "--market", market)
    script("analyze_panel.py")


def simulation():
    for stage in STAGES:
        script("run_simulation.py", "--stage", stage, *workers())


def analysis():
    for name in ("analyse_simulation.py", "analyse_weighted.py", "analyse_estimators.py"):
        script(name)


def legacy():
    import pandas as pd

    from curvedowndate.legacy import load_snapshot, read_reference
    from curvedowndate.protocol import max_relative_deviation, snapshot_tables

    results, dates = snapshot_tables(load_snapshot())
    frozen_results, frozen_dates = read_reference()
    out = ROOT / "data" / "processed" / "legacy_oct2026"
    out.mkdir(parents=True, exist_ok=True)
    results.to_csv(out / "results_by_band.csv", index=False, float_format="%.10g")
    dates.to_csv(out / "dates_and_lambda.csv", index=False, float_format="%.10g")
    print("scenarios:", len(results))
    print("max relative deviation per column (reference stored with 10 significant digits):")
    for key, value in max_relative_deviation(results, frozen_results).items():
        print(f"  {key:26s} {value:.1e}")
    lam_dev = max(
        abs(a - b) / b for a, b in zip(dates["lambda"], frozen_dates["lambda"])
    )
    print(f"  {'lambda (per date)':26s} {lam_dev:.1e}")


def leads():
    script("legacy_analysis.py")


def tables():
    script("make_tables.py")


def figures():
    script("make_figures.py")


def paper():
    if not (ROOT / "paper" / "build.py").exists():
        print("the sources of the manuscript are not part of this copy: the stage is skipped")
        return
    run(sys.executable, "paper/build.py")


COMMANDS = {"test": test, "check": check, "fetch": fetch, "data": data, "panel": panel,
            "simulation": simulation, "analysis": analysis, "legacy": legacy, "leads": leads,
            "tables": tables, "figures": figures, "paper": paper}
ORDER = [name for name in COMMANDS if name != "fetch"]


def main(argv):
    if argv == ["all"]:
        names = ORDER
    elif argv == ["quick"]:
        names = [name for name in ORDER if name != "simulation"]
    else:
        names = argv
    if not names or any(name not in COMMANDS for name in names):
        sys.exit(__doc__)
    for name in names:
        print(f"=== {name} ===", flush=True)
        started = time.perf_counter()
        COMMANDS[name]()
        print(f"=== {name}: done in {time.perf_counter() - started:.0f} s ===", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
