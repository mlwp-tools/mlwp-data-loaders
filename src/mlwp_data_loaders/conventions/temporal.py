"""Conventions for the time trait axis: reference, lead and valid times."""

import numpy as np
import pandas as pd
import xarray as xr
from mlwp_data_specs.api import TIME_TRAIT_ATTR, Time

from mlwp_data_loaders.conventions._dims import TIME_DIMS, order_dims

REQUIRED_COORDS = {
    Time.FORECAST: ("reference_time", "lead_time"),
    Time.OBSERVATION: ("valid_time",),
}
COORD_ATTRS = {
    "reference_time": {"standard_name": "forecast_reference_time"},
    "lead_time": {"standard_name": "forecast_period"},
    "valid_time": {"standard_name": "time"},
}
LONG_NAMES = {
    "reference_time": "forecast reference time",
    "lead_time": "lead time",
    "valid_time": "valid time",
}
# mlwp-data-specs requires the units of lead_time as an attribute, although
# xarray then refuses to write lead_time: drop it before writing
# (mlwp-data-specs#39)
LEAD_TIME_UNITS = "hours"
# Units of a numeric lead_time that mlwp-data-specs accepts, as numpy units
NUMERIC_UNITS = {"s": "s", "seconds": "s", "h": "h", "hours": "h"}
# Attributes xarray keeps in the encoding of times, which block writing them
ENCODING_ATTRS = ("units", "calendar")


def apply_time_conventions(ds: xr.Dataset, trait: Time, **names: str) -> xr.Dataset:
    """
    Apply the time conventions to ``ds`` and set its time trait.

    - ``reference_time`` and ``valid_time`` become ``datetime64[ns]``, and
      ``lead_time`` becomes ``timedelta64[ns]``. A numeric ``lead_time`` with
      units of seconds or hours is converted, and so are numeric times with CF
      units such as ``"hours since 2026-01-01"``.
    - They get their CF standard names. ``units`` and ``calendar`` attributes
      are dropped, except the ``units`` of ``lead_time``, which
      mlwp-data-specs requires.
    - A required time coordinate that is a scalar becomes a dimension of
      length one. Data variables that are not dask arrays are first made one
      dask chunk, because adding a dimension to a lazily loaded variable reads
      all of it.
    - Time dimensions are sorted if they are not increasing, and duplicate
      times raise.
    - The time dimensions follow the uncertainty dimension in every variable.

    Parameters
    ----------
    ds : xr.Dataset
        Dataset to apply the conventions to.
    trait : Time
        Time trait profile of ``ds``.
    **names : str
        Names in ``ds`` of the time coordinates that are not already named
        conventionally, e.g. ``reference_time="time", lead_time="step"``.

    Returns
    -------
    xr.Dataset
        ``ds`` with the time conventions and trait attribute applied.
    """
    trait = Time(trait)
    unknown = sorted(set(names) - set(COORD_ATTRS))
    if unknown:
        raise TypeError(
            f"Unknown time coordinates {unknown}, expected some of {list(COORD_ATTRS)}"
        )
    ds = ds.rename({source: name for name, source in names.items() if source != name})
    missing = [name for name in REQUIRED_COORDS[trait] if name not in ds.coords]
    if missing:
        raise ValueError(f"No coordinates {missing} for the {trait.value} profile")

    ds = ds.assign_coords(
        {
            name: _convert(name, ds[name].variable)
            for name in COORD_ATTRS
            if name in ds.coords
        }
    )
    scalars = [name for name in REQUIRED_COORDS[trait] if name not in ds.dims]
    if scalars:
        not_dask = {
            name: var.chunk({dim: -1 for dim in var.dims})
            for name, var in ds.data_vars.items()
            if var.chunks is None
        }
        ds = ds.assign(not_dask).expand_dims(scalars)
    for dim in TIME_DIMS:
        if dim in ds.indexes:
            ds = _sort(ds, dim)
    return order_dims(ds).assign_attrs({TIME_TRAIT_ATTR: trait})


def _convert(name: str, var: xr.Variable) -> xr.Variable:
    """Return the time coordinate ``name`` with the conventional dtype and attributes."""
    attrs = {
        key: value for key, value in var.attrs.items() if key not in ENCODING_ATTRS
    }
    attrs = {"long_name": LONG_NAMES[name], **attrs, **COORD_ATTRS[name]}
    if name == "lead_time":
        values = _as_timedelta(var)
        attrs["units"] = LEAD_TIME_UNITS
    else:
        values = _as_datetime(name, var)
    return xr.Variable(var.dims, values, attrs)


def _as_timedelta(var: xr.Variable) -> np.ndarray:
    """Return the values of ``lead_time`` as ``timedelta64[ns]``."""
    values = var.values
    if values.dtype.kind in "iuf":
        units = var.attrs.get("units")
        if units not in NUMERIC_UNITS:
            raise ValueError(
                f"lead_time is numeric with units {units!r}, "
                f"expected one of {list(NUMERIC_UNITS)}"
            )
        values = pd.to_timedelta(values.ravel(), unit=NUMERIC_UNITS[units])
        values = values.to_numpy().reshape(var.shape)
    if values.dtype.kind != "m":
        raise TypeError(f"lead_time has dtype {values.dtype}, expected timedelta64")
    return values.astype("timedelta64[ns]")


def _as_datetime(name: str, var: xr.Variable) -> np.ndarray:
    """Return the values of the time coordinate ``name`` as ``datetime64[ns]``."""
    if var.dtype.kind in "iuf" and " since " in str(var.attrs.get("units", "")):
        var = xr.conventions.decode_cf_variable(name, var)
    values = var.values
    if values.dtype.kind != "M":
        raise TypeError(f"{name} has dtype {values.dtype}, expected datetime64")
    return values.astype("datetime64[ns]")


def _sort(ds: xr.Dataset, dim: str) -> xr.Dataset:
    """Sort ``ds`` along the time dimension ``dim`` if needed; raise on duplicates."""
    index = ds.indexes[dim]
    if index.has_duplicates:
        duplicates = [str(value) for value in index[index.duplicated()].unique()]
        raise ValueError(f"Duplicate {dim} values: {duplicates}")
    if not index.is_monotonic_increasing:
        ds = ds.sortby(dim)
    return ds
