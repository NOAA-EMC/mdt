"""Local NetCDF forecast metadata survives prep and cache refresh."""

import json

import dask.array as da
import numpy as np
import pytest
import xarray as xr

from mdt.config import ConfigParser
from mdt.dag import DAGBuilder
from mdt.prep import check_caches, config_fingerprint, run_prep
from mdt.tasks.data import load_data


@pytest.fixture
def forecast(tmp_path):
    """Write two forecasts that verify at the same hour."""
    files = [tmp_path / "first.nc", tmp_path / "second.nc"]
    for path, field in zip(files, [12.0, 24.0], strict=True):
        xr.Dataset(
            {"field": (("time", "lat", "lon"), [[[field]]])},
            coords={"time": np.array(["2025-01-02T00"], dtype="datetime64[s]"), "lat": [42.0], "lon": [-100.0]},
        ).to_netcdf(path)

    manifest = tmp_path / "forecast.json"
    entries = {
        "first.nc": {"forecast_reference_time": "2025-01-01T00:00:00Z"},
        str(files[1]): {"forecast_reference_time": "2025-01-01T12:00:00+00:00"},
    }
    manifest.write_text(json.dumps(entries))
    return {"files": [str(p) for p in files], "forecast_manifest": str(manifest)}, entries


def _assert_forecast(ds, first_lead=24):
    np.testing.assert_array_equal(ds["time"], np.array(["2025-01-02", "2025-01-02"], dtype="datetime64[s]"))
    np.testing.assert_array_equal(ds["valid_time"], ds["time"])
    np.testing.assert_array_equal(ds["lead_time"], np.array([first_lead, 12], dtype="timedelta64[h]"))
    assert isinstance(ds["field"].data, da.Array)
    np.testing.assert_array_equal(ds["field"].values.ravel(), [12.0, 24.0])


def test_manifest_preserves_overlapping_decoded_valid_times(forecast):
    """Both cycles retain their own identity and lazy field values."""
    kwargs, _ = forecast
    with load_data("model", "ceres_local", kwargs) as ds:
        _assert_forecast(ds)
        np.testing.assert_array_equal(ds["forecast_reference_time"], np.array(["2025-01-01T00", "2025-01-01T12"], dtype="datetime64[s]"))


@pytest.mark.parametrize("role", ["forecast_reference_time", "forecast_period"])
def test_manifest_rejects_conflicting_cf_metadata(forecast, role):
    """A manifest cannot overwrite contradictory CF metadata."""
    kwargs, _ = forecast
    path = kwargs["files"][0]
    with xr.open_dataset(path) as source:
        ds = source.load()
    actual = np.datetime64("2024-12-31") if role == "forecast_reference_time" else np.timedelta64(6, "h")
    ds.assign_coords(existing=xr.DataArray(actual, attrs={"standard_name": role})).to_netcdf(path, mode="w")
    with pytest.raises(ValueError, match=r"first.nc.*conflict.*existing"):
        load_data("model", "ceres_local", kwargs)


def test_manifest_rejects_requested_file_without_entry(forecast):
    """Every requested file requires its own manifest entry."""
    kwargs, _ = forecast
    with open(kwargs["forecast_manifest"], "w") as stream:
        json.dump({}, stream)
    with pytest.raises(ValueError, match=r"forecast_manifest.*first.nc"):
        load_data("model", "ceres_local", kwargs)


@pytest.mark.parametrize("dataset_type", ["ceres_local", "gfs"])
def test_valid_time_only_file_remains_readable_without_opt_in(forecast, dataset_type):
    """The ordinary reader requires only valid time."""
    kwargs, _ = forecast
    with load_data("model", dataset_type, {"files": kwargs["files"][0], "engine": "netcdf4"}) as ds:
        assert ds["field"].compute().item() == 12.0
        assert "lead_time" not in ds
        assert "forecast_reference_time" not in ds


def test_prep_persists_forecast_identity_and_retrieves_again_on_manifest_edit(tmp_path, forecast):
    """Prepared data retain provenance and refresh when the manifest changes."""
    kwargs, entries = forecast
    config_kwargs = {**kwargs, "forecast_manifest": "forecast.json"}
    cfg = tmp_path / "run.yml"
    cfg.write_text(
        "data:\n"
        "  model:\n"
        "    type: ceres_local\n"
        f"    kwargs: {json.dumps(config_kwargs)}\n"
        "prep:\n"
        f"  store_dir: {tmp_path / 'prep'}\n"
        "execution:\n"
        "  orchestrator: dask\n"
        "  clusters:\n"
        "    compute: {mode: local, workers: 1}\n"
    )
    config = ConfigParser(cfg)
    result = run_prep(config)[0]
    assert result["status"] == "retrieved", result
    with xr.open_zarr(result["store_path"]) as ds:
        _assert_forecast(ds)
    assert run_prep(config)[0]["status"] == "cached"
    entries["first.nc"]["forecast_reference_time"] = "2025-01-01T06:00:00Z"
    with open(kwargs["forecast_manifest"], "w") as stream:
        json.dump(entries, stream)

    with pytest.raises(RuntimeError, match="configuration changed since prep"):
        check_caches(config, DAGBuilder(config).build())
    result = run_prep(config)[0]
    assert result["status"] == "retrieved", result
    with xr.open_zarr(result["store_path"]) as ds:
        _assert_forecast(ds, first_lead=18)


def test_prep_fingerprint_tracks_manifest_contents(forecast):
    """Editing the same path changes cache identity."""
    kwargs, entries = forecast
    first = config_fingerprint("ceres_local", kwargs)
    entries["first.nc"]["forecast_reference_time"] = "2025-01-01T06:00:00Z"
    with open(kwargs["forecast_manifest"], "w") as stream:
        json.dump(entries, stream)
    assert config_fingerprint("ceres_local", kwargs) != first


def test_prep_reports_missing_manifest_as_dataset_failure(tmp_path):
    """A missing manifest follows prep's normal per-dataset failure contract."""
    cfg = tmp_path / "run.yml"
    cfg.write_text(
        "data:\n"
        "  model:\n"
        "    type: ceres_local\n"
        "    kwargs: {files: source.nc, forecast_manifest: missing.json}\n"
        "prep:\n"
        f"  store_dir: {tmp_path / 'prep'}\n"
    )
    config = ConfigParser(cfg)
    result = run_prep(config)[0]
    assert result["status"] == "failed"
    assert "forecast_manifest" in result["error"]
    assert "missing.json" in result["error"]
