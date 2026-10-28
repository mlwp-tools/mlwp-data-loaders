"""Tests for the time conventions helper."""

from __future__ import annotations

import dask.array
import numpy as np
import pytest
import xarray as xr
from mlwp_data_specs.api import TIME_TRAIT_ATTR, Time

from mlwp_data_loaders.conventions import apply_time_conventions

HOUR = np.timedelta64(1, "h")


def _forecast(times, steps=(0, 6, 12)) -> xr.Dataset:
    """Return a ``(time, step, grid_index)`` dataset named as cfgrib names it."""
    times = np.array(times, dtype="datetime64[s]")
    return xr.Dataset(
        {
            "t2m": (
                ("time", "step", "grid_index"),
                np.zeros((len(times), len(steps), 4)),
            )
        },
        coords={
            "time": ("time", times, {"calendar": "proleptic_gregorian"}),
            "step": ("step", list(steps), {"units": "hours"}),
        },
    )


def test_forecast_renames_converts_and_sets_attrs() -> None:
    """Numeric hours become a timedelta, times are ns, with the CF attributes."""
    ds = apply_time_conventions(
        _forecast(["2026-01-01", "2026-01-02"]),
        Time.FORECAST,
        reference_time="time",
        lead_time="step",
    )

    assert ds["t2m"].dims == ("reference_time", "lead_time", "grid_index")
    assert ds["reference_time"].dtype == np.dtype("datetime64[ns]")
    np.testing.assert_array_equal(ds["lead_time"].values, np.array([0, 6, 12]) * HOUR)
    assert ds["lead_time"].dtype == np.dtype("timedelta64[ns]")
    assert ds["reference_time"].attrs == {
        "long_name": "forecast reference time",
        "standard_name": "forecast_reference_time",
    }
    assert ds["lead_time"].attrs == {
        "long_name": "lead time",
        "standard_name": "forecast_period",
        "units": "hours",
    }
    assert ds.attrs[TIME_TRAIT_ATTR] == Time.FORECAST


def test_sorts_reference_times() -> None:
    """Forecasts given out of order come out sorted, with their data."""
    ds = _forecast(["2026-01-02", "2026-01-01"])
    ds["t2m"][0] = 2.0
    ds = apply_time_conventions(
        ds, Time.FORECAST, reference_time="time", lead_time="step"
    )

    assert ds.indexes["reference_time"].is_monotonic_increasing
    assert (ds["t2m"].sel(reference_time="2026-01-02") == 2.0).all()


def test_duplicate_times_raise() -> None:
    """Two forecasts with the same reference time can't be told apart."""
    ds = _forecast(["2026-01-01", "2026-01-01"])
    with pytest.raises(ValueError, match="Duplicate reference_time.*2026-01-01"):
        apply_time_conventions(
            ds, Time.FORECAST, reference_time="time", lead_time="step"
        )


def test_observation_times_become_ns() -> None:
    """Microsecond valid times (pandas 3) become ns, with ``standard_name: time``."""
    times = np.array(["2026-01-01T00", "2026-01-01T01"], dtype="datetime64[us]")
    ds = xr.Dataset(
        {"t2m": (("point_index", "validdate"), np.zeros((3, 2)))},
        coords={"validdate": times},
    )
    ds = apply_time_conventions(ds, Time.OBSERVATION, valid_time="validdate")

    assert ds["t2m"].dims == ("valid_time", "point_index")
    assert ds["valid_time"].dtype == np.dtype("datetime64[ns]")
    assert ds["valid_time"].attrs["standard_name"] == "time"
    assert ds.attrs[TIME_TRAIT_ATTR] == Time.OBSERVATION


def test_decodes_numeric_cf_times() -> None:
    """Numeric times with CF units such as ``hours since ...`` are decoded."""
    ds = xr.Dataset(
        {"t2m": (("valid_time",), np.zeros(2))},
        coords={
            "valid_time": ("valid_time", [0, 6], {"units": "hours since 2026-01-01"})
        },
    )
    ds = apply_time_conventions(ds, Time.OBSERVATION)

    assert ds["valid_time"].values[1] == np.datetime64("2026-01-01T06", "ns")
    assert "units" not in ds["valid_time"].attrs


def test_scalar_times_become_dims_without_reading(tmp_path) -> None:
    """A single forecast gets length-one dims; lazily loaded data stays unread."""
    source = _forecast(["2026-01-01"])
    source["time"].attrs = {}
    source.to_zarr(tmp_path / "fc.zarr")
    ds = xr.open_zarr(tmp_path / "fc.zarr", chunks=None, decode_timedelta=False)
    ds = ds.isel(time=0, step=1)
    ds = apply_time_conventions(
        ds, Time.FORECAST, reference_time="time", lead_time="step"
    )

    assert ds["t2m"].dims == ("reference_time", "lead_time", "grid_index")
    assert isinstance(ds["t2m"].data, dask.array.Array)
    np.testing.assert_array_equal(ds["lead_time"].values, [6 * HOUR])


def test_lead_time_with_other_units_raises() -> None:
    """A numeric lead time in units the specs don't accept is not guessed."""
    ds = _forecast(["2026-01-01"])
    ds["step"].attrs["units"] = "days"
    with pytest.raises(ValueError, match="days"):
        apply_time_conventions(
            ds, Time.FORECAST, reference_time="time", lead_time="step"
        )


def test_unknown_and_missing_coordinates_raise() -> None:
    """Names must be conventional time coordinates, and required ones must exist."""
    ds = _forecast(["2026-01-01"])
    with pytest.raises(TypeError, match="init_time"):
        apply_time_conventions(ds, Time.FORECAST, init_time="time")
    with pytest.raises(ValueError, match="lead_time"):
        apply_time_conventions(ds, Time.FORECAST, reference_time="time")
