"""Integrity of the frozen October-2026 snapshot."""
import hashlib

import numpy as np
import pandas as pd
import pytest

from curvedowndate.legacy import QUOTES, legacy_dir, legacy_table

ISIN_PATTERN = r"DE[A-Z0-9]{10}"


def test_frozen_files_match_recorded_hashes():
    root = legacy_dir()
    for line in (root / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, name = line.split(maxsplit=1)
        assert hashlib.sha256((root / name.strip()).read_bytes()).hexdigest() == digest, name


def test_clean_table_matches_price_columns_of_package_file():
    # L-DQ-1: the package file has intact prices but a corrupted ISIN column.
    raw = pd.read_csv(legacy_dir() / "prices_three_dates.csv")
    tab = legacy_table()
    assert raw.shape == (43, 6)
    for day in QUOTES:
        assert np.array_equal(raw["dirty_" + day].to_numpy(float), tab["dirty_" + day].to_numpy(float))
    assert not raw["isin"].astype(str).str.fullmatch(ISIN_PATTERN).any()


def test_snapshot_universe():
    tab = legacy_table()
    assert len(tab) == 43
    assert tab["isin"].astype(str).str.fullmatch(ISIN_PATTERN).all()
    assert tab["isin"].is_unique
    assert tab["maturity"].is_unique
