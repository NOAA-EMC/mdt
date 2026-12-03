"""Forecast lead selection and delegated time-match contract."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr


def test_lead_stream_selects_overlaps_without_dropping_forecast_identity():
    """The same valid time can select a different record for each lead."""
    from mdt.windowed_pairing import _forecast_index, _select_forecast_lead

    times = pd.to_datetime(["2025-01-02", "2025-01-01", "2025-01-02"])
    model = xr.Dataset(
        {"forecast": ("time", [24.0, 10.0, 21.0])},
        coords={
            "time": times,
            "forecast_reference_time": ("time", pd.to_datetime(["2025-01-01", "2025-01-01", "2025-01-02"])),
            "lead_time": ("time", [24, 0, 0], {"units": "hours"}),
        },
    ).chunk(time=1)
    zero = _select_forecast_lead(_forecast_index(model), 0)
    day = _select_forecast_lead(_forecast_index(model), 86400)
    assert zero.tolist() == [1, 2]
    assert day.tolist() == [0]
    assert model.forecast.isel(time=day).chunks


def test_forecast_stream_requires_identity_even_if_time_is_unique():
    """A valid-time-only NetCDF-like input cannot manufacture lead labels."""
    from mdt.windowed_pairing import _forecast_index

    data = xr.Dataset(coords={"time": pd.to_datetime(["2025-01-02"])})
    with pytest.raises(ValueError, match="forecast_manifest"):
        _forecast_index(data)


def test_monet_supplies_tolerance_counts(mocker):
    """The MDT wrapper does not do a second nearest lookup."""
    from mdt.tasks.pairing import pair_data

    data = xr.Dataset({"forecast": ("time", [2.0])}, coords={"time": pd.to_datetime(["2025-01-02"])})
    result = data.copy()
    result.attrs["monet_time_match"] = '{"n_paired":1,"excluded":{"out_of_time_tolerance":2}}'
    backend = mocker.patch("monet.util.combinetool.pair", return_value=result)

    actual = pair_data("lead", "nearest", data, data, {"time_match": "nearest", "time_tolerance": "1h", "materialize": False})
    assert backend.call_args.kwargs["time_tolerance"] == "1h"
    assert actual.attrs["mdt_pairing"] == result.attrs["monet_time_match"]


def test_per_lead_sample_count_remains_lazy_and_counts_finite_pairs():
    """Sample counts exclude station gaps and use the same observations once."""
    from mdt.tasks.statistics import compute_statistics

    data = xr.Dataset({"obs": ("time", [1.0, np.nan, 3.0]), "mod": ("time", [2.0, 4.0, np.inf])}).chunk(time=1)
    result = compute_statistics("lead", ["mb"], data, {"include_sample_count": True})
    assert hasattr(result["n"].data, "dask")
    assert result["n"].compute().item() == 1
    assert result["mb"].compute().item() == 1.0
