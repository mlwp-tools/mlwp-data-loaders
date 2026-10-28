"""The conventional order of the dimensions of every variable."""

from collections.abc import Iterable

import xarray as xr

UNCERTAINTY_DIMS = ("member", "quantile")
TIME_DIMS = ("reference_time", "lead_time", "valid_time")
SPACE_DIMS = ("grid_index", "point_index")


def canonical_dims(dims: Iterable[str]) -> tuple[str, ...]:
    """
    Return ``dims`` in the conventional order.

    The uncertainty dimension comes first, then the time dimensions, then any
    other dimensions (e.g. levels) in their given order, and the space
    dimension last: it is never split, so each chunk holds whole fields.

    Parameters
    ----------
    dims : iterable of str
        Dimensions of one variable.

    Returns
    -------
    tuple of str
        The same dimensions, e.g. ``("member", "reference_time", "lead_time",
        "grid_index")``.
    """
    dims = tuple(dims)
    first = [dim for dim in UNCERTAINTY_DIMS + TIME_DIMS if dim in dims]
    last = [dim for dim in SPACE_DIMS if dim in dims]
    return (
        *first,
        *(dim for dim in dims if dim not in first and dim not in last),
        *last,
    )


def order_dims(ds: xr.Dataset) -> xr.Dataset:
    """Transpose the variables of ``ds`` whose dimensions are not in the conventional order.

    Variables already in order are left alone, so a dataset that follows the
    conventions gets no new dask layers.
    """
    transposed = {
        name: var.transpose(*canonical_dims(var.dims))
        for name, var in ds.variables.items()
        if var.dims != canonical_dims(var.dims)
    }
    data_vars = {name: var for name, var in transposed.items() if name in ds.data_vars}
    coords = {name: var for name, var in transposed.items() if name not in data_vars}
    return ds.assign(data_vars).assign_coords(coords)
