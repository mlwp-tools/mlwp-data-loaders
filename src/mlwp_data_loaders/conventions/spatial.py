"""Conventions for the space trait axis: the space dimension and latitude/longitude."""

import numpy as np
import xarray as xr
from mlwp_data_specs.api import SPACE_TRAIT_ATTR, Space

from mlwp_data_loaders.conventions._dims import order_dims

SPACE_DIM = {Space.GRID: "grid_index", Space.POINT: "point_index"}
COORD_ATTRS = {
    "latitude": {"standard_name": "latitude", "units": "degrees_north"},
    "longitude": {"standard_name": "longitude", "units": "degrees_east"},
}
ELEVATION_ATTRS = {"standard_name": "surface_altitude", "units": "m"}
# Attributes giving the range of the source longitudes, which wrapping changes
RANGE_ATTRS = ("valid_min", "valid_max", "valid_range")


def apply_space_conventions(
    ds: xr.Dataset,
    trait: Space,
    *,
    dim: str | None = None,
    latitude: str = "latitude",
    longitude: str = "longitude",
) -> xr.Dataset:
    """
    Apply the space conventions to ``ds`` and set its space trait.

    - ``dim`` is renamed to ``grid_index`` (grid) or ``point_index`` (point).
      A coordinate named after it, e.g. station codes, is kept on the renamed
      dimension.
    - ``latitude`` and ``longitude`` are renamed to their conventional names
      and become float64 numpy coordinates with their CF attributes.
    - Longitudes are wrapped to [-180, 180). Only their values change, not the
      order of the data.
    - A point ``elevation`` coordinate gets its CF attributes.
    - The space dimension becomes the last dimension of every variable.

    Only stacked layouts, with one space dimension, are supported: wrapping
    the longitudes of a ``(latitude, longitude)`` grid would reorder its data.

    Parameters
    ----------
    ds : xr.Dataset
        Dataset with one space dimension.
    trait : Space
        Space trait profile of ``ds``.
    dim : str, optional
        Name of the space dimension in ``ds``, if it is not already the
        conventional one (e.g. ``values`` from cfgrib).
    latitude, longitude : str, default: "latitude", "longitude"
        Names of the latitude and longitude coordinates in ``ds``.

    Returns
    -------
    xr.Dataset
        ``ds`` with the space conventions and trait attribute applied.
    """
    trait = Space(trait)
    space_dim = SPACE_DIM[trait]
    if dim is not None and dim != space_dim:
        ds = ds.rename_dims({dim: space_dim})
    if space_dim not in ds.dims:
        raise NotImplementedError(
            f"Only datasets with a {space_dim!r} dimension are supported, "
            f"not dimensions {sorted(ds.dims)}"
        )

    names = {"latitude": latitude, "longitude": longitude}
    missing = [source for source in names.values() if source not in ds.variables]
    if missing:
        raise ValueError(f"No coordinates {missing} in the dataset")
    ds = ds.rename({source: name for name, source in names.items() if source != name})
    ds = ds.set_coords([name for name in (*names, "elevation") if name in ds.data_vars])

    coords = {}
    for name in names:
        coord = ds[name]
        if coord.dims != (space_dim,):
            raise ValueError(f"{name} has dims {coord.dims}, expected ({space_dim!r},)")
        values = coord.values.astype(np.float64)
        attrs = coord.attrs
        if name == "longitude":
            values = _wrap_longitudes(values)
            attrs = {key: v for key, v in attrs.items() if key not in RANGE_ATTRS}
        coords[name] = (
            space_dim,
            values,
            {"long_name": name, **attrs, **COORD_ATTRS[name]},
        )
    if trait == Space.POINT and "elevation" in ds.coords:
        elevation = ds["elevation"]
        coords["elevation"] = (
            elevation.dims,
            elevation.values,
            {**elevation.attrs, **ELEVATION_ATTRS},
        )

    ds = ds.assign_coords(coords)
    return order_dims(ds).assign_attrs({SPACE_TRAIT_ATTR: trait})


def _wrap_longitudes(values: np.ndarray) -> np.ndarray:
    """Shift longitudes into [-180, 180) by one turn where needed.

    Unlike ``(lon + 180) % 360 - 180``, this leaves longitudes already in range
    exactly as they are, so grids from different sources still compare equal,
    and the shift itself is exact in floating point.
    """
    values = np.where(values >= 180.0, values - 360.0, values)
    values = np.where(values < -180.0, values + 360.0, values)
    if ((values < -180.0) | (values >= 180.0)).any():
        raise ValueError("Longitudes must be within [-540, 540) degrees")
    return values
