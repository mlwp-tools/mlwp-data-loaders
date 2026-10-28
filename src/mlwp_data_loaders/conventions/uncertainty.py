"""Conventions for the uncertainty trait axis: the ensemble ``member`` coordinate."""

import numpy as np
import xarray as xr
from mlwp_data_specs.api import UNCERTAINTY_TRAIT_ATTR, Uncertainty

from mlwp_data_loaders.conventions._dims import order_dims

MEMBER_ATTRS = {
    "standard_name": "realization",
    "units": "1",
    "long_name": "ensemble member number",
}


def apply_uncertainty_conventions(
    ds: xr.Dataset, member_dim: str = "number"
) -> xr.Dataset:
    """
    Apply the uncertainty conventions to ``ds`` and set its uncertainty trait.

    - ``member_dim`` is renamed to ``member``, both as a dimension and as a
      scalar coordinate (one member selected from an ensemble).
    - Numeric string labels (e.g. ``"0"``, ``"1"``) are cast to integers.
      Labels are never renumbered by position.
    - ``member`` gets the CF attributes of the ``realization`` standard name.
    - ``member`` becomes the first dimension of every variable that has it.
    - The trait is ``ensemble`` if ``member`` is a dimension, and
      ``deterministic`` otherwise (no member, or a scalar one).

    Parameters
    ----------
    ds : xr.Dataset
        Dataset whose member coordinate, if any, is ``member_dim`` (or already
        ``member``).
    member_dim : str, default: "number"
        Name of the member coordinate in ``ds``; cfgrib calls it ``number``.

    Returns
    -------
    xr.Dataset
        ``ds`` with the uncertainty conventions and trait attribute applied.
    """
    if "quantile" in ds.dims:
        raise NotImplementedError("There are no conventions for quantiles yet")
    if member_dim != "member" and (member_dim in ds.variables or member_dim in ds.dims):
        ds = ds.rename({member_dim: "member"})

    if "member" in ds.coords:
        member = ds["member"]
        values = member.values
        if values.dtype.kind in "OSU":
            values = values.astype(np.int64)
        ds = ds.assign_coords(
            member=(member.dims, values, {**member.attrs, **MEMBER_ATTRS})
        )

    trait = Uncertainty.ENSEMBLE if "member" in ds.dims else Uncertainty.DETERMINISTIC
    return order_dims(ds).assign_attrs({UNCERTAINTY_TRAIT_ATTR: trait})
