"""
Conventions for the coordinates of each trait axis.

Loaders call the three helpers last, so that every dataset follows the same
conventions on every trait axis, including some that mlwp-data-specs does not
check (see ``doc/adr/ADR-001_trait-axis-conventions.md``)::

    ds = apply_time_conventions(ds, Time.FORECAST)
    ds = apply_space_conventions(ds, Space.GRID)
    ds = apply_uncertainty_conventions(ds)

Each helper sets the trait attribute of its axis, reads and changes only
coordinates, and puts the dimensions of every variable in the order of
:func:`canonical_dims`, so the order of the calls does not matter.
"""

from mlwp_data_loaders.conventions._dims import canonical_dims
from mlwp_data_loaders.conventions.spatial import apply_space_conventions
from mlwp_data_loaders.conventions.temporal import apply_time_conventions
from mlwp_data_loaders.conventions.uncertainty import apply_uncertainty_conventions

__all__ = [
    "apply_space_conventions",
    "apply_time_conventions",
    "apply_uncertainty_conventions",
    "canonical_dims",
]
