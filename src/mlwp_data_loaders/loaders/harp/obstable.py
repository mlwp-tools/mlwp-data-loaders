"""Loader for reading HARP SQLite observation tables."""

from __future__ import annotations

import sqlite3

import pandas as pd
import xarray as xr
from mlwp_data_specs.api import Space, Time

from mlwp_data_loaders.conventions import (
    apply_space_conventions,
    apply_time_conventions,
    apply_uncertainty_conventions,
)

COORDS = {
    "longitude": "lon",
    "latitude": "lat",
    "valid_time": "validdate",
    "code": "SID",
    "elevation": "elev",
}


def load_dataset(
    paths: str | list[str], variables: list[str] | None = None, **kwargs
) -> xr.Dataset:
    """
    Load HARP observation datasets from SQLite files.

    Parameters
    ----------
    paths : str | list[str]
        Path to the SQLite file. Currently only supports a single path.
    variables : list[str] | None, optional
        List of variables to select. If None, all variables except coordinates are read.
    **kwargs
        Additional arguments (currently ignored, provided for compatibility).

    Returns
    -------
    xr.Dataset
        The loaded xarray Dataset.
    """
    if isinstance(paths, list):
        if len(paths) > 1:
            raise NotImplementedError(
                "Reading from multiple SQLite-files not implemented"
            )
        path = paths[0]
    else:
        path = paths

    # Connect to the sqlite file
    conn = sqlite3.connect(path)

    if variables is None:
        # Retrieve all variables by checking the table columns and filtering out known coords
        variables_query = pd.read_sql_query("SELECT * FROM SYNOP LIMIT 0", conn)
        variables = [
            var for var in variables_query.columns if var not in COORDS.values()
        ]

    # Read the station details (coordinates) using SID as code
    codes = pd.read_sql(
        "SELECT SID as code, MIN(lat) AS latitude, MIN(lon) AS longitude, elev AS elevation FROM SYNOP GROUP BY SID",
        conn,
        index_col="code",
    ).to_xarray()

    # Read the data
    query = f"""
        SELECT SID as code, validdate as valid_time, {", ".join(variables)}
        FROM SYNOP
    """

    df = pd.read_sql(
        query,
        conn,
        index_col=["code", "valid_time"],
        parse_dates={"valid_time": {"unit": "s"}},
    )

    ds = df.to_xarray()

    # Align coordinates using the code index
    lon_values = codes["longitude"].sel(code=ds["code"]).values
    lat_values = codes["latitude"].sel(code=ds["code"]).values
    elevation_values = codes["elevation"].sel(code=ds["code"]).values

    ds = ds.assign_coords(
        longitude=("code", lon_values),
        latitude=("code", lat_values),
        elevation=("code", elevation_values),
    )
    ds = apply_time_conventions(ds, Time.OBSERVATION)
    ds = apply_space_conventions(ds, Space.POINT, dim="code")
    return apply_uncertainty_conventions(ds)
