"""Tests for bounded execution inside a shared Dask allocation."""

import networkx as nx
import numpy as np
import pandas as pd
import pytest
import xarray as xr


def test_window_boundaries_own_observations_once():
    """Observations have one owner while nearby forecast samples are shared."""
    from mdt.bounded_run import observation_windows

    obs = pd.DatetimeIndex(["2026-01-01T23:30", "2026-01-02T00:00"])
    windows = observation_windows(obs, 1)
    assert windows == [(pd.Timestamp("2026-01-01"), pd.Timestamp("2026-01-02")), (pd.Timestamp("2026-01-02"), pd.Timestamp("2026-01-03"))]


def test_driver_bounds_and_releases_tasks():
    """Admission limits cover complete tasks and their dependencies."""
    from distributed import Client, LocalCluster

    from mdt.bounded_run import RunLimits, execute_graph

    graph = nx.DiGraph()
    for i in range(4):
        graph.add_node(f"s{i}", task_type="compute_statistics")
        graph.add_node(f"p{i}", task_type="generate_plot")
        graph.add_edge(f"s{i}", f"p{i}")

    def start(node, parents):
        return client.submit(abs, -1, pure=False) if not parents else client.submit(abs, parents[0], pure=False)

    with (
        LocalCluster(n_workers=2, threads_per_worker=1, processes=False, protocol="inproc", dashboard_address=None) as cluster,
        Client(cluster) as client,
    ):
        peaks = {}
        result = execute_graph(client, graph, RunLimits(1, 2, 2, 1, 1, "/tmp"), start, peaks)
    assert result == dict.fromkeys(graph, "finished")
    assert peaks["compute_statistics"] == peaks["generate_plot"] == 1


def test_checkpoint_is_reused_only_after_publication(tmp_path):
    """An incomplete attempt cannot replace a completed scientific result."""
    from mdt.bounded_run import Checkpoint

    checkpoint = Checkpoint(tmp_path, "test")
    attempt = checkpoint.new_attempt()
    data = xr.Dataset({"value": ("time", np.arange(4))}).chunk(time=2)
    pending = checkpoint.prepare_write(data, attempt)
    assert checkpoint.open() is None
    pending.compute()
    assert checkpoint.open() is None
    checkpoint.publish(attempt)
    xr.testing.assert_identical(checkpoint.open(), data)


def test_limits_reject_non_positive_cap():
    """Explicit zero does not create a permanently blocked queue."""
    from mdt.bounded_run import RunLimits

    with pytest.raises(ValueError, match="max_plots"):
        RunLimits.from_config({"checkpoint_dir": "/tmp", "max_plots": 0})


def test_windowed_pairing_matches_baseline_across_boundary(tmp_path):
    """A nearest match can use a model sample from the neighboring day."""
    from distributed import Client, LocalCluster

    from mdt.bounded_run import Checkpoint
    from mdt.windowed_pairing import prepare_window

    model = xr.Dataset({"forecast": ("time", [2.0, 4.0])}, coords={"time": pd.to_datetime(["2026-01-01 23:45", "2026-01-02 00:15"])}).chunk(time=1)
    obs = xr.Dataset({"obs": ("time", [5.0, 7.0])}, coords={"time": pd.to_datetime(["2026-01-01 23:55", "2026-01-02 00:08"])}).chunk(time=1)

    def nearest(source_data, target_data, **_):
        return xr.merge([source_data.reindex(time=target_data.time, method="nearest"), target_data])

    with LocalCluster(n_workers=2, threads_per_worker=1, processes=True, dashboard_address=None) as cluster, Client(cluster) as client:
        results = []
        for day in (1, 2):
            start = pd.Timestamp(2026, 1, day)
            ckpt = Checkpoint(tmp_path, str(day))
            attempt = ckpt.new_attempt()
            graph = client.submit(
                prepare_window,
                nearest,
                {"source_data": model, "target_data": obs},
                start,
                start + pd.Timedelta(days=1),
                pd.Timedelta("30min"),
                attempt,
            ).result()
            client.compute(graph).result()
            ckpt.publish(attempt)
            results.append(ckpt.open())
        actual = xr.concat(results, dim="time")
        xr.testing.assert_allclose(actual, nearest(model, obs))


def _nearest_pair(source_data, target_data, **_):
    return xr.merge([source_data.reindex(time=target_data.time, method="nearest"), target_data])


def _check_two_points(input_data):
    assert input_data.forecast.values.tolist() == [2.0, 4.0]
    assert input_data.obs.values.tolist() == [5.0, 7.0]


@pytest.mark.parametrize("lose_preparer", [False, True])
def test_windowed_driver_resumes_after_published_pairings(tmp_path, monkeypatch, lose_preparer):
    """Restart uses completed windows and still runs full-period consumers."""
    from distributed import Client, LocalCluster

    from mdt import windowed_pairing
    from mdt.prep import manifest_path_for

    model = xr.Dataset({"forecast": ("time", [2.0, 4.0])}, coords={"time": pd.to_datetime(["2026-01-01 23:45", "2026-01-02 00:15"])}).chunk(time=1)
    obs = xr.Dataset({"obs": ("time", [5.0, 7.0])}, coords={"time": pd.to_datetime(["2026-01-01 23:55", "2026-01-02 00:08"])}).chunk(time=1)
    graph = nx.DiGraph()
    for name in ("model", "obs"):
        path = str(tmp_path / name)
        graph.add_node(name, name=name, task_type="load_data", kwargs={"store_path": path})
        manifest_path_for(path).write_text("version-1")
    graph.add_node("match", task_type="pair_data", method="nearest", target_name="obs", kwargs={"time_tolerance": "30min", "interp_time": True})
    graph.add_node("stats", task_type="compute_statistics")
    graph.add_edges_from([("model", "match"), ("obs", "match"), ("match", "stats")])

    def call(attrs, parents, outputs, _dag):
        kind = attrs["task_type"]
        if kind == "load_data":
            data = model if attrs["name"] == "model" else obs
            return (lambda: data), {}
        if kind == "pair_data":
            return _nearest_pair, {"source_data": outputs["model"], "target_data": outputs["obs"]}
        return _check_two_points, {"input_data": outputs[parents[0]]}

    root = tmp_path / "checkpoints"
    with (
        LocalCluster(n_workers=2, threads_per_worker=1, processes=False, protocol="inproc", dashboard_address=None) as cluster,
        Client(cluster) as client,
    ):
        cfg = {"checkpoint_dir": str(root), "window_days": 1, "max_live_windows": 1}
        lost = set()
        if lose_preparer:
            execute_graph = windowed_pairing.execute_graph
            submit = client.submit

            def reject_dead_worker(*args, workers=None, **kwargs):
                if workers and lost.intersection(workers) and not kwargs.get("allow_other_workers"):
                    pytest.fail("Checkpoint publication still requires the retired preparation worker.")
                return submit(*args, workers=workers, **kwargs)

            def retire_before_publication(client, graph, limits, start, peaks, advance):
                prepared = {}

                def advance_with_loss(node, future):
                    if node.startswith("match/window/") and not lost:
                        if node not in prepared:
                            prepared[node] = client.who_has([future])[future.key][0]
                        else:
                            owner = prepared[node]
                            client.retire_workers(workers=[owner], close_workers=True)
                            assert owner not in client.scheduler_info()["workers"]
                            lost.add(owner)
                    return advance(node, future)

                return execute_graph(client, graph, limits, start, peaks, advance_with_loss)

            monkeypatch.setattr(client, "submit", reject_dead_worker)
            monkeypatch.setattr(windowed_pairing, "execute_graph", retire_before_publication)

        assert windowed_pairing.execute_windowed(client, graph, cfg, "1GiB", call) == dict.fromkeys(graph, "finished")
        assert bool(lost) is lose_preparer
        before = {p: p.stat().st_mtime_ns for p in root.glob("*/complete.json")}
        assert len(before) == 2
        assert windowed_pairing.execute_windowed(client, graph, cfg, "1GiB", call) == dict.fromkeys(graph, "finished")
        assert {p: p.stat().st_mtime_ns for p in root.glob("*/complete.json")} == before


def test_lazy_statistics_use_all_valid_samples(tmp_path):
    """An annual-style reduction weights chunks by sample count, not equally."""
    from mdt.tasks.statistics import compute_statistics
    from mdt.windowed_pairing import _statistics_graph

    paired = xr.Dataset({"obs": ("time", [0.0, np.nan, 0.0]), "mod": ("time", [1.0, 100.0, 3.0])}).chunk(time=(1, 2))
    options = {"obs_var": "obs", "mod_var": "mod", "dim": "time"}
    expected = compute_statistics("example", ["rmse"], paired.compute(), options)
    output = tmp_path / "stats.csv"
    graph = _statistics_graph(
        compute_statistics, {"name": "example", "metrics": ["rmse"], "input_data": paired, "kwargs": {**options, "savename": str(output)}}
    )
    assert not output.exists()
    actual = graph.compute()
    xr.testing.assert_allclose(actual["rmse"], expected["rmse"])
    assert output.is_file()


def test_consumer_projects_requested_variables_before_budget_check():
    """A figure that only needs two fields does not reserve a third large field."""
    from mdt.windowed_pairing import _run_consumer

    data = xr.Dataset({"forecast": ("time", [1.0, 2.0]), "obs": ("time", [3.0, 4.0]), "unrelated": ("grid", np.zeros(10_000))}).chunk(
        {"grid": 2_000}
    )

    def check(input_data, kwargs):
        assert set(input_data.data_vars) == {"forecast", "obs"}
        assert "input_variables" not in kwargs
        return input_data.nbytes

    assert _run_consumer(check, {"input_data": data, "kwargs": {"input_variables": ["forecast", "obs"]}}, 100, "small") == 32


def test_published_lazy_chunks_use_more_than_one_worker(tmp_path):
    """A single pairing pipeline can spread its write graph over the worker pool."""
    from time import sleep

    import dask.array as da
    from distributed import Client, LocalCluster, get_task_stream

    from mdt.bounded_run import Checkpoint

    def slow_block(block):
        sleep(0.05)
        return block + 1

    data = xr.Dataset({"value": ("time", da.arange(16, chunks=1).map_blocks(slow_block, dtype="int64"))})
    checkpoint = Checkpoint(tmp_path, "parallel")
    attempt = checkpoint.new_attempt()
    graph = checkpoint.prepare_write(data, attempt)
    with (
        LocalCluster(n_workers=2, threads_per_worker=1, processes=True, dashboard_address=None) as cluster,
        Client(cluster) as client,
        get_task_stream(client=client) as tasks,
    ):
        client.compute(graph).result()
    workers = {task["worker"] for task in tasks.data if "store-map" in str(task["key"])}
    assert len(workers) == 2
    checkpoint.publish(attempt)
    np.testing.assert_array_equal(checkpoint.open().value, np.arange(1, 17))


def _write_virtual_forecast(model, store, original):
    import icechunk
    import zarr

    raw = np.asarray(model.forecast, dtype="<f8")
    original.write_bytes(raw.tobytes())
    prefix = original.parent.as_uri() + "/"
    settings = icechunk.RepositoryConfig()
    settings.set_virtual_chunk_container(icechunk.VirtualChunkContainer(url_prefix=prefix, store=icechunk.local_filesystem_store("/")))
    repo = icechunk.Repository.create(icechunk.local_filesystem_storage(store), config=settings, authorize_virtual_chunk_access={prefix: None})
    session = repo.writable_session(branch="main")
    model.drop_vars("forecast").to_zarr(session.store, zarr_format=3, consolidated=False)
    group = zarr.open_group(session.store, mode="a")
    group.create_array(
        "forecast",
        shape=raw.shape,
        chunks=(1, 2, 2),
        dtype="<f8",
        dimension_names=("time", "lat", "lon"),
        compressors=None,
    )
    for i in range(raw.shape[0]):
        session.store.set_virtual_ref(f"forecast/c/{i}/0/0", original.as_uri(), offset=i * raw[i].nbytes, length=raw[i].nbytes)
    session.commit("reference local forecast bytes")


@pytest.mark.parametrize(("method", "virtual"), [("nearest", False), ("bilinear", False), ("nearest", True)])
def test_prepared_forecasts_with_real_spatial_pairing(tmp_path, monkeypatch, method, virtual):
    """Prepared Zarr through real spatial interpolation, checkpoints, and statistics."""
    if virtual:
        pytest.importorskip("icechunk")
    from distributed import Client, LocalCluster

    from mdt.config import ConfigParser
    from mdt.dag import DAGBuilder
    from mdt.dask_engine import DaskEngine
    from mdt.prep import PrepManifest, dataset_fingerprint, store_for_dataset
    from mdt.tasks.pairing import pair_data
    from mdt.tasks.statistics import compute_statistics
    from mdt.windowed_pairing import _open_windows

    monkeypatch.chdir(tmp_path)
    config_file = tmp_path / "test.yaml"
    model_settings = (
        "{type: gfs, kwargs: {files: [forecast.raw]}, zarr_store: {enabled: true, backend: icechunk, icechunk_url: ./virtual}}"
        if virtual
        else "{type: gfs}"
    )
    config_file.write_text(f"""
data:
  forecast: {model_settings}
  stations: {{type: ish_lite}}
prep:
  store_dir: ./prepared
pairing:
  stations:
    source: forecast
    target: stations
    method: {method}
    kwargs: {{interp_time: true, time_tolerance: 1h}}
statistics:
  scores:
    input: stations
    metrics: [rmse]
    kwargs: {{obs_var: obs, mod_var: forecast, dim: [time, node], savename: scores.csv}}
execution:
  orchestrator: dask
  allocation: {{worker_memory_limit: 1GiB, worker_local_directory: /tmp}}
  clusters:
    compute: {{mode: allocation}}
  bounded_run: {{window_days: 1, checkpoint_dir: ./checkpoints}}
""")
    config = ConfigParser(config_file)
    times = pd.to_datetime(["2025-01-01T22:00", "2025-01-02T00:00", "2025-01-02T02:00", "2025-01-02T04:00"])
    model = xr.Dataset(
        {"forecast": (("time", "lat", "lon"), np.arange(16, dtype=float).reshape(4, 2, 2))},
        coords={"time": times, "lat": [40.0, 41.0], "lon": [-105.0, -104.0]},
    ).chunk(time=1)
    obs = xr.Dataset(
        {"obs": (("time", "node"), [[3.0, 4.0], [4.0, 5.0]])},
        coords={"time": pd.to_datetime(["2025-01-01T23:00", "2025-01-02T01:00"]), "lat": ("node", [40.0, 41.0]), "lon": ("node", [-105.0, -104.0])},
    ).chunk(time=1)
    for name, data in (("forecast", model), ("stations", obs)):
        store, backend = store_for_dataset(config, name)
        manifest = PrepManifest.begin(name, store, backend, dataset_fingerprint(config, name), [])
        if backend == "icechunk":
            _write_virtual_forecast(data, store, tmp_path / "forecast.raw")
        else:
            data.to_zarr(store, zarr_format=2)
        manifest.complete(covered_dates=[])

    expected = pair_data("baseline", method, model, obs, {"interp_time": True, "time_tolerance": "1h", "materialize": False})
    assert expected.forecast.chunks
    eager_baseline = expected.compute(scheduler="synchronous")
    expected.close()
    expected_rmse = compute_statistics("baseline", ["rmse"], eager_baseline, {"obs_var": "obs", "mod_var": "forecast", "dim": ["time", "node"]})
    root = tmp_path / "checkpoints"
    with LocalCluster(n_workers=2, threads_per_worker=1, processes=True, dashboard_address=None) as cluster, Client(cluster) as client:
        result = DaskEngine(DAGBuilder(config).build(), config, client=client).execute()
        assert all(status == "finished" for status in result.values())
        checkpoints = list(root.glob("*/complete.json"))
        assert len(checkpoints) == 2
        actual = _open_windows(*(str(path.parent) for path in checkpoints)).sortby("time")
        xr.testing.assert_allclose(actual, eager_baseline)
        np.testing.assert_allclose(pd.read_csv(tmp_path / "scores.csv")["rmse"], expected_rmse["rmse"].mean(skipna=True).compute().item())

        def active_weights():
            from axis.core import _WORKER_CACHE

            return [key for key in _WORKER_CACHE if key.startswith("weights_")]

        assert not any(client.run(active_weights).values())


def test_mdt_pairs_through_monet_axis():
    """The resolved MONET runtime provides the AXIS backend."""
    from importlib.metadata import version

    from monet.util import resample

    assert version("monet").startswith("3.")
    assert resample.has_axis


def test_bounded_zarr_saves_more_than_one_worker_budget(tmp_path):
    """A local Zarr export streams even when its full array exceeds the budget."""
    from distributed import Client, LocalCluster

    from mdt.prep import manifest_path_for
    from mdt.windowed_pairing import execute_windowed

    times = pd.date_range("2026-01-01", periods=512, freq="5min")
    model = xr.Dataset({"forecast": ("time", np.arange(512, dtype=float))}, coords={"time": times}).chunk(time=32)
    obs = xr.Dataset({"obs": ("time", np.arange(512, dtype=float))}, coords={"time": times}).chunk(time=32)
    output = tmp_path / "result.zarr"
    graph = nx.DiGraph()
    for name in ("model", "obs"):
        path = str(tmp_path / name)
        graph.add_node(name, name=name, task_type="load_data", kwargs={"store_path": path})
        manifest_path_for(path).write_text("version-1")
    graph.add_node("match", task_type="pair_data", method="nearest", target_name="obs", kwargs={"time_tolerance": "30min", "interp_time": True})
    graph.add_node("export", task_type="save_data")
    graph.add_edges_from([("model", "match"), ("obs", "match"), ("match", "export")])

    def call(attrs, parents, outputs, _dag):
        kind = attrs["task_type"]
        if kind == "load_data":
            return (lambda: model if attrs["name"] == "model" else obs), {}
        if kind == "pair_data":
            return _nearest_pair, {"source_data": outputs["model"], "target_data": outputs["obs"]}
        from mdt.tasks.data import save_data

        return save_data, {"name": "export", "data": outputs[parents[0]], "backend": "zarr", "url": str(output), "kwargs": {}}

    with (
        LocalCluster(n_workers=2, threads_per_worker=1, processes=False, protocol="inproc", dashboard_address=None) as cluster,
        Client(cluster) as client,
    ):
        settings = {"checkpoint_dir": str(tmp_path / "checkpoints"), "window_days": 1}
        result = execute_windowed(client, graph, settings, "2KiB", call)
    assert result == dict.fromkeys(graph, "finished")
    xr.testing.assert_identical(xr.open_zarr(output), _nearest_pair(model, obs))


def test_terminal_plot_releases_matplotlib_figures():
    """A saved terminal figure does not accumulate in a long-lived worker."""
    from matplotlib import pyplot

    from mdt.windowed_pairing import _run_consumer

    previous = set(pyplot.get_fignums())
    pyplot.figure()
    with_existing = set(pyplot.get_fignums())
    try:
        result = _run_consumer(pyplot.figure, {}, 100, "terminal-plot", discard_figures=True)
        assert result is None
        assert set(pyplot.get_fignums()) == with_existing
    finally:
        for index in set(pyplot.get_fignums()) - previous:
            pyplot.close(index)


def test_zarr_export_publication_restores_previous_result(tmp_path):
    """An incomplete export must leave the previous result accessible."""
    from mdt.windowed_pairing import _publish_zarr_export

    target = tmp_path / "result.zarr"
    target.mkdir()
    (target / "marker").write_text("previous result")
    attempt = tmp_path / "attempt"
    attempt.mkdir()

    with pytest.raises(FileNotFoundError):
        _publish_zarr_export(attempt, target)
    assert (target / "marker").read_text() == "previous result"
