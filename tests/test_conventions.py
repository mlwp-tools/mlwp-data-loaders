"""Tests for the properties the three convention helpers share."""

from __future__ import annotations

import itertools

import dask.array as da
import numpy as np
import pytest
import xarray as xr
from mlwp_data_specs import validate_dataset
from mlwp_data_specs.api import Space, Time

from mlwp_data_loaders.conventions import (
    apply_space_conventions,
    apply_time_conventions,
    apply_uncertainty_conventions,
    canonical_dims,
)

HELPERS = {
    "time": lambda ds: apply_time_conventions(ds, Time.FORECAST),
    "space": lambda ds: apply_space_conventions(ds, Space.GRID),
    "uncertainty": apply_uncertainty_conventions,
}


def _ensemble(reads: list | None = None) -> xr.Dataset:
    """Return a lazy ensemble forecast with conventional names in an unconventional order.

    Every block of its data that dask computes is appended to ``reads``.
    """

    def read(block):
        if reads is not None:
            reads.append(1)
        return block

    # With meta given, map_blocks doesn't call read to infer it
    data = da.zeros((6, 3, 2, 4, 2), chunks=(6, 1, 1, 2, 2)).map_blocks(
        read, meta=np.empty((0,) * 5)
    )
    return xr.Dataset(
        {
            "t2m": (
                ("grid_index", "lead_time", "reference_time", "member", "level"),
                data,
            )
        },
        coords={
            "member": [0, 1, 2, 3],
            "reference_time": np.array(["2026-01-01", "2026-01-02"], "datetime64[ns]"),
            "lead_time": np.array([0, 6, 12], "timedelta64[h]").astype("m8[ns]"),
            "latitude": ("grid_index", np.linspace(40.0, 60.0, 6)),
            "longitude": ("grid_index", np.linspace(0.0, 350.0, 6)),
        },
    )


def _apply(ds: xr.Dataset, order) -> xr.Dataset:
    """Apply the helpers named in ``order`` one after the other."""
    for name in order:
        ds = HELPERS[name](ds)
    return ds


def test_canonical_dims() -> None:
    """Uncertainty, then time, then other dims in their order, then space."""
    dims = ("grid_index", "level", "lead_time", "x", "member", "reference_time")
    assert canonical_dims(dims) == (
        "member",
        "reference_time",
        "lead_time",
        "level",
        "x",
        "grid_index",
    )


@pytest.mark.parametrize("order", list(itertools.permutations(HELPERS)))
def test_order_of_calls_does_not_matter(order) -> None:
    """Any order of the three helpers gives the same, valid dataset."""
    expected = _apply(_ensemble(), HELPERS)
    ds = _apply(_ensemble(), order)

    xr.testing.assert_identical(ds, expected)
    assert ds["t2m"].dims == (
        "member",
        "reference_time",
        "lead_time",
        "level",
        "grid_index",
    )
    assert not validate_dataset(ds).has_fails()


def test_conventional_dataset_is_unchanged_and_unread() -> None:
    """A second pass adds no dask layer, and no pass reads any data."""
    reads = []
    ds = _apply(_ensemble(reads), HELPERS)
    again = _apply(ds, HELPERS)

    xr.testing.assert_identical(again, ds)
    assert len(again.__dask_graph__().layers) == len(ds.__dask_graph__().layers)
    assert reads == []
