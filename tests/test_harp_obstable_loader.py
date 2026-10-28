"""Tests for the HARP obstable loader on a small SQLite file."""

from __future__ import annotations

import sqlite3

import numpy as np
import pandas as pd
import pytest

from mlwp_data_loaders.api import load_and_validate_dataset
from mlwp_data_loaders.loaders.harp.obstable import load_dataset

LOADER = "mlwp_data_loaders.loaders.harp.obstable"
TIMES = pd.date_range("2026-01-01", periods=3, freq="h")


@pytest.fixture
def obstable(tmp_path) -> str:
    """Write a SYNOP table with two stations and three times."""
    stations = pd.DataFrame(
        {
            "SID": [6447, 6451],
            "lat": [50.8, 51.2],
            "lon": [4.4, 2.9],
            "elev": [100.0, 4.0],
        }
    )
    # HARP stores valid times as unix seconds
    validdate = pd.DataFrame({"validdate": TIMES.as_unit("s").asi8})
    rows = stations.merge(validdate, how="cross")
    rows["T2m"] = np.arange(len(rows), dtype=float)
    path = str(tmp_path / "OBSTABLE.sqlite")
    with sqlite3.connect(path) as conn:
        rows.to_sql("SYNOP", conn, index=False)
    return path


def test_load_dataset_follows_the_conventions(obstable) -> None:
    """Stations are ``point_index`` with their codes and elevation; times are ns."""
    ds = load_dataset(obstable)

    assert list(ds.data_vars) == ["T2m"]
    assert ds["T2m"].dims == ("valid_time", "point_index")
    assert ds["code"].values.tolist() == [6447, 6451]
    np.testing.assert_array_equal(ds["valid_time"].values, TIMES.values)
    assert ds["valid_time"].dtype == np.dtype("datetime64[ns]")
    assert ds.sel(code=6451)["elevation"].item() == 4.0
    assert ds["elevation"].attrs["standard_name"] == "surface_altitude"
    assert ds["T2m"].sel(code=6451).values.tolist() == [3.0, 4.0, 5.0]


def test_load_and_validate_dataset_passes_validation(obstable) -> None:
    """The loaded dataset passes the mlwp-data-specs validation."""
    _, report = load_and_validate_dataset(
        obstable, loader=LOADER, return_validation_report=True
    )
    if report.has_fails():
        report.console_print()
    assert not report.has_fails()
