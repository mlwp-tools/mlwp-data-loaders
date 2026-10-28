"""Tests for the space conventions helper."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr
from mlwp_data_specs.api import SPACE_TRAIT_ATTR, Space

from mlwp_data_loaders.conventions import apply_space_conventions


def _grid(longitudes, dim: str = "values") -> xr.Dataset:
    """Return a ``(dim, step)`` dataset on a grid with ``longitudes``, as cfgrib names it."""
    n = len(longitudes)
    return xr.Dataset(
        {"t2m": ((dim, "step"), np.zeros((n, 2)))},
        coords={
            "lat": (dim, np.linspace(40.0, 60.0, n, dtype=np.float32)),
            "lon": (dim, longitudes, {"valid_range": [0.0, 360.0], "comment": "kept"}),
        },
    )


def test_renames_wraps_and_sets_attrs() -> None:
    """The space dim and lat/lon are renamed; longitudes are wrapped to [-180, 180)."""
    ds = apply_space_conventions(
        _grid([0.0, 90.0, 180.0, 270.0, 359.5]),
        Space.GRID,
        dim="values",
        latitude="lat",
        longitude="lon",
    )

    assert ds["t2m"].dims == ("step", "grid_index")
    np.testing.assert_array_equal(
        ds["longitude"].values, [0.0, 90.0, -180.0, -90.0, -0.5]
    )
    assert ds["latitude"].dtype == ds["longitude"].dtype == np.float64
    assert ds["latitude"].attrs == {
        "long_name": "latitude",
        "standard_name": "latitude",
        "units": "degrees_north",
    }
    # The range of the source longitudes no longer holds; other attrs are kept
    assert ds["longitude"].attrs == {
        "long_name": "longitude",
        "comment": "kept",
        "standard_name": "longitude",
        "units": "degrees_east",
    }
    assert ds.attrs[SPACE_TRAIT_ATTR] == Space.GRID


def test_longitudes_in_range_are_unchanged() -> None:
    """In-range longitudes keep every bit, so grids from other sources still match."""
    longitudes = np.array([-180.0, -17.49, 74.11, 125.183, 179.99999999999997])
    ds = apply_space_conventions(
        _grid(longitudes), Space.GRID, dim="values", latitude="lat", longitude="lon"
    )

    np.testing.assert_array_equal(ds["longitude"].values, longitudes)


def test_longitudes_beyond_one_turn_raise() -> None:
    """Longitudes more than one turn out of range are not guessed."""
    with pytest.raises(ValueError, match="540"):
        apply_space_conventions(
            _grid([0.0, 600.0]),
            Space.GRID,
            dim="values",
            latitude="lat",
            longitude="lon",
        )


def test_keeps_source_long_name() -> None:
    """A long name from the source is kept, the CF attributes are overwritten."""
    ds = _grid([0.0, 1.0], dim="grid_index").rename(lat="latitude", lon="longitude")
    ds["latitude"].attrs = {"long_name": "grid latitude", "units": "degrees"}
    ds = apply_space_conventions(ds, Space.GRID)

    assert ds["latitude"].attrs["long_name"] == "grid latitude"
    assert ds["latitude"].attrs["units"] == "degrees_north"


def test_points_keep_station_codes() -> None:
    """Station codes stay a coordinate on ``point_index``; elevation gets its attrs."""
    ds = xr.Dataset(
        {"t2m": (("code", "valid_time"), np.zeros((2, 3)))},
        coords={
            "code": [6447, 6451],
            "latitude": ("code", [50.8, 51.2]),
            "longitude": ("code", [4.4, 2.9]),
            "elevation": ("code", [100.0, 4.0]),
        },
    )
    ds = apply_space_conventions(ds, Space.POINT, dim="code")

    assert ds["t2m"].dims == ("valid_time", "point_index")
    assert ds["code"].dims == ("point_index",)
    assert ds.sel(code=6451)["elevation"].item() == 4.0
    assert ds["elevation"].attrs == {"standard_name": "surface_altitude", "units": "m"}
    assert ds.attrs[SPACE_TRAIT_ATTR] == Space.POINT


def test_latitude_longitude_as_data_variables() -> None:
    """Latitude and longitude given as data variables become coordinates."""
    ds = _grid([0.0, 1.0], dim="grid_index").reset_coords(["lat", "lon"])
    ds = apply_space_conventions(ds, Space.GRID, latitude="lat", longitude="lon")

    assert list(ds.data_vars) == ["t2m"]
    assert {"latitude", "longitude"} <= set(ds.coords)


def test_missing_coordinates_raise() -> None:
    """A dataset without the named latitude/longitude raises, naming them."""
    with pytest.raises(ValueError, match="latitude"):
        apply_space_conventions(_grid([0.0, 1.0]), Space.GRID, dim="values")


def test_regular_grid_raises() -> None:
    """Datasets with latitude/longitude dims are not supported yet."""
    ds = xr.Dataset(
        {"t2m": (("latitude", "longitude"), np.zeros((2, 3)))},
        coords={"latitude": [50.0, 51.0], "longitude": [0.0, 1.0, 2.0]},
    )
    with pytest.raises(NotImplementedError, match="grid_index"):
        apply_space_conventions(ds, Space.GRID)
