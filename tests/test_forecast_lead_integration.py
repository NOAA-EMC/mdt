"""Run two forecast leads through real MONET/AXIS pairing on a local allocation."""

import ast
import json
import logging
from inspect import signature

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from distributed import Client, LocalCluster
from monet.util.combinetool import pair
from test_bounded_run import _write_virtual_forecast

from mdt.config import ConfigParser
from mdt.dag import DAGBuilder
from mdt.dask_engine import DaskEngine
from mdt.prep import PrepManifest, dataset_fingerprint, run_prep, store_for_dataset


@pytest.mark.skipif("time_match" not in signature(pair).parameters, reason="Requires the MONET forecast lead matching revision.")
@pytest.mark.parametrize("source", ["zarr", "icechunk", "netcdf_manifest", "empty_lead"])
def test_bounded_forecast_leads_match_independent_whole_period_pairings(tmp_path, monkeypatch, caplog, source):
    """Match each lead independently through the bounded Dask workflow."""
    if source == "icechunk":
        pytest.importorskip("icechunk")
    monkeypatch.chdir(tmp_path)
    model_settings = (
        "{type: gfs, kwargs: {files: [forecast.raw]}, zarr_store: {enabled: true, backend: icechunk, icechunk_url: ./virtual}}"
        if source == "icechunk"
        else "{type: gfs}"
    )
    if source == "netcdf_manifest":
        model_settings = "{type: gfs, kwargs: {files: [cycle-a.nc, cycle-b.nc, cycle-c.nc], forecast_manifest: cycle-times.json}}"
    requested_leads = "[0h, 24h, 48h]" if source == "empty_lead" else "[0h, 24h]"
    config_file = tmp_path / "forecast.yaml"
    config_file.write_text(f"""
data:
  forecast: {model_settings}
  stations: {{type: ish_lite}}
prep:
  store_dir: ./prepared
pairing:
  paired:
    source: forecast
    target: stations
    method: nearest
    forecast_leads: {requested_leads}
    kwargs: {{time_tolerance: 30min}}
statistics:
  scores:
    input: paired
    metrics: [rmse, mb]
    kwargs: {{obs_var: obs, mod_var: forecast, dim: [time, node], savename: scores.csv}}
plots:
  scatter:
    input: paired
    type: scatter
    kwargs: {{x: obs, y: forecast, savename: scatter.png}}
save:
  matches:
    input: paired
    backend: zarr
    url: ./matched.zarr
execution:
  orchestrator: dask
  allocation: {{worker_memory_limit: 1GiB, worker_local_directory: /tmp}}
  clusters:
    compute: {{mode: allocation}}
  bounded_run: {{window_days: 1, max_live_windows: 1, max_pairings: 1, checkpoint_dir: ./checkpoints}}
""")
    config = ConfigParser(config_file)
    valid = pd.to_datetime(["2025-01-02T00:00", "2025-01-02T00:00", "2025-01-02T02:00"])
    lead = pd.to_timedelta([24, 0, 0], unit="h")
    model = xr.Dataset(
        {"forecast": (("time", "lat", "lon"), np.broadcast_to(np.array([16.0, 10.0, 11.0])[:, None, None], (3, 2, 2)))},
        coords={
            "time": valid,
            "valid_time": ("time", valid),
            "forecast_reference_time": ("time", valid - lead),
            "lead_time": ("time", lead),
            "lat": [40.0, 41.0],
            "lon": [-105.0, -104.0],
        },
    ).chunk(time=1)
    if source == "empty_lead":
        remote_valid = pd.to_datetime(["2025-01-15T00:00"])
        remote_lead = pd.to_timedelta([48], unit="h")
        late = model.isel(time=[0]).assign_coords(
            time=remote_valid,
            valid_time=("time", remote_valid),
            forecast_reference_time=("time", remote_valid - remote_lead),
            lead_time=("time", remote_lead),
        )
        model = xr.concat([model, late], dim="time")
    obs = xr.Dataset(
        {"obs": (("time", "node"), [[8.0, 9.0], [8.0, np.nan], [8.0, 9.0], [8.0, 9.0]])},
        coords={
            "time": pd.to_datetime(["2025-01-01T23:30", "2025-01-02T00:30", "2025-01-02T02:00", "2025-01-02T04:00"]),
            "lat": ("node", [40.0, 41.0]),
            "lon": ("node", [-105.0, -104.0]),
        },
    ).chunk(time=1)
    for name, dataset in (("forecast", model), ("stations", obs)):
        if source == "netcdf_manifest" and name == "forecast":
            for filename, records in (("cycle-a.nc", [0]), ("cycle-b.nc", [1]), ("cycle-c.nc", [2])):
                model.isel(time=records).drop_vars(["forecast_reference_time", "lead_time", "valid_time"]).to_netcdf(tmp_path / filename)
            (tmp_path / "cycle-times.json").write_text(
                json.dumps(
                    {
                        "cycle-a.nc": {"forecast_reference_time": "2025-01-01T00:00:00Z"},
                        "cycle-b.nc": {"forecast_reference_time": "2025-01-02T00:00:00Z"},
                        "cycle-c.nc": {"forecast_reference_time": "2025-01-02T02:00:00Z"},
                    }
                )
            )
            continue
        store, backend = store_for_dataset(config, name)
        manifest = PrepManifest.begin(name, store, backend, dataset_fingerprint(config, name), [])
        if backend == "icechunk":
            _write_virtual_forecast(dataset, store, tmp_path / "forecast.raw")
        else:
            dataset.to_zarr(store, zarr_format=2)
        manifest.complete(covered_dates=[])
    if source == "netcdf_manifest":
        prep = {row["dataset"]: row for row in run_prep(config)}
        assert prep["forecast"]["status"] == "retrieved", prep["forecast"]
        assert prep["stations"]["status"] == "cached", prep["stations"]

    caplog.set_level(logging.INFO, logger="mdt.windowed_pairing")

    def run(client):
        results = DaskEngine(DAGBuilder(config).build(), config, client=client).execute()
        assert results
        for node, status in results.items():
            assert status == ("skipped" if node.endswith("__lead-172800s") else "finished")
        lines = [record.getMessage() for record in caplog.records if record.getMessage().startswith("Bounded run peak concurrency:")]
        peaks = ast.literal_eval(lines[-1].partition(": ")[2])
        assert peaks["pair_window"] == 1

    with LocalCluster(n_workers=2, threads_per_worker=1, processes=True, dashboard_address=None) as cluster, Client(cluster) as client:
        run(client)
        markers = {path: path.stat().st_mtime_ns for path in (tmp_path / "checkpoints").glob("*/complete.json")}
        assert len(markers) == (6 if source == "empty_lead" else 4)
        caplog.clear()
        run(client)
        assert {path: path.stat().st_mtime_ns for path in (tmp_path / "checkpoints").glob("*/complete.json")} == markers

    fields = [
        "forecast",
        "obs",
        "matched_forecast_reference_time",
        "matched_forecast_valid_time",
        "matched_forecast_lead_time",
        "forecast_time_offset",
    ]
    for seconds, records, expected_errors, time_rows, excluded in (
        (0, [1, 2], [2, 1, 2, 3, 2], 3, 1),
        (86400, [0], [8, 7, 8], 2, 2),
    ):
        suffix = f"__lead-{seconds}s"
        expected = pair(model.isel(time=records), obs, method="nearest", time_match="nearest", time_tolerance="30min")
        try:
            baseline = expected.compute(scheduler="synchronous")
        finally:
            expected.close()
        with xr.open_zarr(tmp_path / f"matched{suffix}.zarr") as actual:
            xr.testing.assert_allclose(actual[fields], baseline[fields])
            counts = json.loads(actual.attrs["mdt_pairing"])
            independent_counts = json.loads(baseline.attrs["monet_time_match"])
            assert json.loads(actual.attrs["monet_time_match"]) == counts
            assert counts["n_paired"] == independent_counts["n_paired"] == time_rows
            assert counts["excluded"]["out_of_time_tolerance"] == independent_counts["excluded"]["out_of_time_tolerance"] == excluded
            assert actual.matched_forecast_reference_time.values[0] == model.forecast_reference_time.values[records[0]]
            np.testing.assert_array_equal(actual.forecast_time_offset.values[:2], pd.to_timedelta([30, -30], unit="min").to_numpy())
        scores = pd.read_csv(tmp_path / f"scores{suffix}.csv")
        assert len(scores) == 1
        assert scores["n"].item() == len(expected_errors)
        assert scores["rmse"].item() == pytest.approx(np.sqrt(np.mean(np.square(expected_errors))))
        assert scores["mb"].item() == pytest.approx(np.mean(expected_errors))
        assert (tmp_path / f"scatter{suffix}.png").stat().st_size > 0

    assert len(list(tmp_path.glob("scores*.csv"))) == 2
    assert len(list(tmp_path.glob("scatter*.png"))) == 2
    assert len(list(tmp_path.glob("matched*.zarr"))) == 2
