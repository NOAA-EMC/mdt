"""Expand prepared point matchups into independently published time windows."""

from __future__ import annotations

import asyncio
import json
import logging
import shutil
from collections import defaultdict
from dataclasses import dataclass
from itertools import zip_longest
from pathlib import Path
from tempfile import mkdtemp
from threading import Lock
from typing import TYPE_CHECKING, Any, cast
from uuid import uuid4

import dask
import networkx as nx
import numpy as np
import pandas as pd
import xarray as xr
from dask.utils import parse_bytes

from mdt import __version__
from mdt.bounded_run import WORKER_SLOT, Checkpoint, RunLimits, execute_graph, observation_windows, zarr_write_options
from mdt.prep import manifest_path_for

if TYPE_CHECKING:
    from collections.abc import Callable

    from distributed import Client, Future

logger = logging.getLogger(__name__)
_worker_lock = Lock()
_window_owners: dict[str, Any] = {}


def _time_index(data: xr.Dataset) -> pd.DatetimeIndex:
    if "time" not in data.indexes or not isinstance(data.indexes["time"], pd.DatetimeIndex):
        raise ValueError("Bounded pairing requires an indexed one-dimensional datetime time coordinate.")
    index = data.indexes["time"]
    if index.hasnans:
        raise ValueError("Bounded pairing requires valid datetime coordinates.")
    return index


@dataclass(frozen=True)
class ForecastIndex:
    """Only time coordinates needed to plan lead-specific windows."""

    valid: pd.DatetimeIndex
    lead: pd.TimedeltaIndex


def _forecast_index(data: xr.Dataset) -> ForecastIndex:
    from mdt.tasks.data import _time_delta

    valid = _time_index(data)
    clue = "Supply forecast time coordinates or a forecast_manifest when preparing local NetCDF data."
    if not {"forecast_reference_time", "lead_time"} <= set(data.coords):
        raise ValueError(f"Multi-lead pairing needs forecast_reference_time and lead_time. {clue}")
    ref = data["forecast_reference_time"]
    lead = data["lead_time"]
    for coord in (ref, lead):
        if coord.dims not in ((), ("time",)):
            raise ValueError(f"Multi-lead coordinate {coord.name!r} must be scalar or indexed by time.")
    if ref.dtype.kind != "M":
        raise ValueError(f"Multi-lead pairing requires decoded datetime forecast_reference_time. {clue}")
    reference = pd.DatetimeIndex(np.broadcast_to(ref.values, valid.shape))
    periods = pd.TimedeltaIndex(np.broadcast_to(_time_delta(lead).values, valid.shape))
    if reference.hasnans or periods.hasnans or (periods < pd.Timedelta(0)).any():
        raise ValueError("Multi-lead pairing requires nonmissing initializations and nonnegative leads.")
    if not (reference + periods == valid).all():
        raise ValueError("Forecast initialization plus lead does not equal the model valid time.")
    return ForecastIndex(valid, periods)


def _select_forecast_lead(index: ForecastIndex, seconds: int) -> np.ndarray:
    indices = np.flatnonzero(index.lead == pd.Timedelta(seconds=seconds))
    if not len(indices):
        raise ValueError(f"Requested forecast lead {seconds}s is missing from the prepared input.")
    times = index.valid[indices]
    if not times.is_unique:
        raise ValueError(f"Forecast lead {seconds}s contains duplicate valid times.")
    return indices[np.argsort(times, kind="stable")]


def _read_inputs(task: Callable[..., Any], kwargs: dict[str, Any], forecast: bool) -> tuple[pd.DatetimeIndex, bool, ForecastIndex | None]:
    with _worker_lock, dask.config.set(scheduler="synchronous"):
        with task(**kwargs) as data:
            index = _time_index(data)
            moving = any("time" in data[coord].dims for coord in ("lat", "lon", "latitude", "longitude") if coord in data)
            return index, moving, _forecast_index(data) if forecast else None


def prepare_window(
    pair: Callable[..., Any],
    kwargs: dict[str, Any],
    start: pd.Timestamp,
    stop: pd.Timestamp,
    tolerance: pd.Timedelta,
    attempt: Path,
    forecast_positions: np.ndarray | None = None,
) -> Any:
    """Construct a delayed Zarr write for observations owned by one window."""
    source, target = kwargs["source_data"], kwargs["target_data"]
    if forecast_positions is not None:
        from mdt.tasks.data import _time_delta

        source = source.isel(time=forecast_positions)
        reference = source["forecast_reference_time"]
        if not reference.dims:
            reference = reference.broadcast_like(source["time"])
        lead = _time_delta(source["lead_time"])
        if not lead.dims:
            lead = lead.broadcast_like(source["time"])
        source = source.assign_coords(forecast_reference_time=("time", reference.values), lead_time=("time", lead.values))
    obs_time = _time_index(target)
    model_time = _time_index(source)
    if not model_time.is_unique or not model_time.is_monotonic_increasing or model_time.empty:
        raise ValueError("Select a forecast stream with unique, increasing valid times, for example a single lead time.")
    target = target.isel(time=(obs_time >= start) & (obs_time < stop))
    # Keep the neighboring samples too. A window near a forecast boundary
    # must see the same interpolation bracket as the whole-period pairing.
    times = _time_index(target)
    left = max(0, model_time.searchsorted(times.min() - tolerance, side="left") - 1)
    right = min(len(model_time), model_time.searchsorted(times.max() + tolerance, side="right") + 1)
    source = source.isel(time=slice(left, right))
    options = {**kwargs.get("kwargs", {}), "materialize": False}
    if forecast_positions is not None:
        options["time_match"] = "nearest"
    with _worker_lock, dask.config.set(scheduler="synchronous"):
        paired = pair(**{**kwargs, "source_data": source, "target_data": target, "kwargs": options})
        if not isinstance(paired, xr.Dataset):
            raise ValueError("Bounded pairing requires an xarray Dataset result.")
        try:
            paired_time = _time_index(paired)
            sliced = paired.isel(time=(paired_time >= start) & (paired_time < stop))
            write = Checkpoint.prepare_write(sliced, attempt)
        except BaseException:
            paired.close()
            raise
        # The delayed write only carries an AXIS weight key. Keep the
        # native regridder on this worker until every chunk is written.
        if getattr(paired, "_close", None) is not None:
            _window_owners[str(attempt)] = paired
        return write


def _open_windows(*paths: str) -> xr.Dataset:
    datasets = [xr.open_zarr(Path(path) / "data.zarr", chunks={}) for path in paths]
    combined = xr.concat(datasets, dim="time", data_vars="minimal", coords="minimal", compat="equals", join="exact")
    provenance = [json.loads(ds.attrs["mdt_pairing"]) for ds in datasets if "mdt_pairing" in ds.attrs]
    if provenance:
        summary = json.dumps(
            {
                **provenance[0],
                "n_paired": sum(item["n_paired"] for item in provenance),
                "excluded": {"out_of_time_tolerance": sum(item["excluded"]["out_of_time_tolerance"] for item in provenance)},
            }
        )
        combined.attrs["mdt_pairing"] = summary
        if "monet_time_match" in combined.attrs:
            combined.attrs["monet_time_match"] = summary
    return cast(xr.Dataset, combined)


def _close_window(attempt: str) -> None:
    owned = _window_owners.pop(attempt, None)
    if owned is not None:
        owned.close()


async def _cleanup_windows(attempts: list[str]) -> None:
    # Client.run executes on the worker event loop. AXIS cleanup uses a
    # synchronous Dask client to unregister the worker plugin.
    for attempt in attempts:
        await asyncio.to_thread(_close_window, attempt)


def _prepare_owned_window(
    pair: Callable[..., Any],
    kwargs: dict[str, Any],
    start: pd.Timestamp,
    stop: pd.Timestamp,
    tolerance: pd.Timedelta,
    attempt: Path,
    forecast_positions: np.ndarray | None,
) -> tuple[Any, str | None]:
    from distributed import get_worker

    write = prepare_window(pair, kwargs, start, stop, tolerance, attempt, forecast_positions)
    owner = get_worker().address if str(attempt) in _window_owners else None
    return write, owner


def _cleanup_published_window(client: Client, attempt: Path, owner: str | None) -> None:
    if owner is None:
        return
    try:
        if owner in client.scheduler_info(n_workers=-1)["workers"]:
            client.run(_cleanup_windows, [str(attempt)], workers=[owner])
    except Exception:
        logger.warning("Could not release pairing weights for published window %s", attempt, exc_info=True)


def _project_consumer(kwargs: dict[str, Any], name: str) -> dict[str, Any]:
    options = dict(kwargs.get("kwargs", {}))
    if "input_variables" not in options:
        return kwargs
    fields = options.pop("input_variables")
    data = kwargs.get("input_data")
    if (
        not isinstance(data, xr.Dataset)
        or not isinstance(fields, list)
        or not fields
        or not all(isinstance(field, str) and field in data.data_vars for field in fields)
    ):
        raise ValueError(f"{name!r}: input_variables must list data variables from its single xarray Dataset input.")
    return {**kwargs, "input_data": data[fields], "kwargs": options}


def _run_consumer(task: Callable[..., Any], kwargs: dict[str, Any], budget: int, name: str, *, discard_figures: bool = False) -> Any:
    kwargs = _project_consumer(kwargs, name)
    inputs = [value for value in kwargs.values() if isinstance(value, (xr.Dataset, xr.DataArray))]
    inputs.extend(value for value in (kwargs.get("named_inputs") or {}).values() if isinstance(value, (xr.Dataset, xr.DataArray)))
    if sum(value.nbytes for value in {id(value): value for value in inputs}.values()) >= budget:
        raise ValueError(f"Inputs to {name!r} exceed the per-worker memory budget. Use a smaller input or a memory-suitable allocation profile.")
    with _worker_lock, dask.config.set(scheduler="synchronous"):
        if not discard_figures:
            return task(**kwargs)
        from matplotlib import pyplot

        previous = set(pyplot.get_fignums())
        try:
            task(**kwargs)
        finally:
            for newly_created in set(pyplot.get_fignums()) - previous:
                pyplot.close(newly_created)
    return None


def _prepare_zarr_export(task: Callable[..., Any], kwargs: dict[str, Any], budget: int, node: str, attempt: Path) -> Any:
    data = kwargs["data"]
    variables = data.variables.values() if isinstance(data, xr.Dataset) else (*data.coords.values(), data)
    if any(var.dtype.kind == "O" for var in variables):
        # Existing MDT object sanitization can need the values to infer a
        # concrete dtype. Keep that path under the original input guard.
        return _run_consumer(task, kwargs, budget, node)
    options = zarr_write_options(data, kwargs.get("kwargs") or {})
    return data.drop_encoding().to_zarr(attempt / "data.zarr", mode="w", compute=False, **options)


def _publish_zarr_export(attempt: Path, target: Path) -> None:
    old_store = attempt / "previous.zarr"
    if target.exists():
        target.rename(old_store)
    try:
        (attempt / "data.zarr").rename(target)
    except OSError:
        if old_store.exists():
            old_store.rename(target)
        raise


def _can_stream_zarr(kwargs: dict[str, Any]) -> bool:
    special = {"append_dim", "chunk_store", "compute", "mode", "region", "synchronizer"}
    return kwargs.get("backend") == "zarr" and "://" not in kwargs["url"] and not (special & (kwargs.get("kwargs") or {}).keys())


_LAZY_SCALAR_METRICS = {"rmse", "mse", "mae", "mb"}


def _write_statistics(
    results: dict[str, Any], name: str, savename: str | None, model_grouped: bool, role: str | None, source: str | None
) -> dict[str, Any]:
    from mdt.tasks.statistics import _save_combined_statistics, _save_statistics

    if savename:
        if model_grouped:
            _save_combined_statistics(name, results, savename)
        else:
            _save_statistics(name, results, savename, reference_role=role, reference_source=source)
    return results


def _statistics_graph(task: Callable[..., Any], kwargs: dict[str, Any]) -> Any:
    """Submit native MONET reductions over all chunks and save only their small results."""
    kwargs = _project_consumer(kwargs, kwargs["name"])
    options = dict(kwargs["kwargs"])
    savename = options.pop("savename", None)
    data = kwargs["input_data"]
    dim = options.get("model_dim", data.attrs.get("mdt_model_dim", "model"))
    with _worker_lock, dask.config.set(scheduler="synchronous"):
        results = task(**{**kwargs, "kwargs": options})
    return dask.delayed(_write_statistics)(
        results, kwargs["name"], savename, dim in data.dims, data.attrs.get("reference_role"), data.attrs.get("reference_source")
    )


def _supports_lazy_statistics(kwargs: dict[str, Any]) -> bool:
    return (
        bool(kwargs.get("metrics"))
        and set(map(str.lower, kwargs["metrics"])) <= _LAZY_SCALAR_METRICS
        and set(kwargs["kwargs"])
        <= {
            "obs_var",
            "mod_var",
            "dim",
            "savename",
            "model_dim",
            "input_variables",
            "include_sample_count",
        }
    )


def _input_identity(attrs: dict[str, Any]) -> tuple[str, str, dict[str, Any]]:
    kwargs = attrs["kwargs"]
    location = kwargs["icechunk_url"] if kwargs.get("use_icechunk") else kwargs["store_path"]
    if "://" in location:
        raise ValueError("Bounded pairing requires prepared stores on a compute-visible filesystem.")
    store = Path(location).resolve()
    return str(store), manifest_path_for(str(store)).read_text(), kwargs


def execute_windowed(
    client: Client,
    dag: nx.DiGraph,
    settings: dict[str, Any],
    worker_memory_limit: str,
    task_call: Callable[..., tuple],
) -> dict[str, str]:
    """Run lazy pairings on the allocation and schedule consumers of completed windows."""
    limits = RunLimits.from_config(settings)
    root = Path(limits.checkpoint_dir).resolve()
    run_id = uuid4().hex
    budget = parse_bytes(worker_memory_limit)
    graph = dag.copy()
    indexes: dict[tuple[str, bool], tuple[pd.DatetimeIndex, bool, ForecastIndex | None]] = {}
    by_pair: dict[str, list[tuple[str, Any, Any, Checkpoint, pd.Timedelta, np.ndarray | None]]] = defaultdict(list)

    def metadata(node: str, forecast: bool = False) -> tuple[pd.DatetimeIndex, bool, ForecastIndex | None]:
        lookup = (node, forecast)
        if lookup not in indexes:
            task, kwargs = task_call(dag.nodes[node], [], {}, dag)
            future = client.submit(_read_inputs, task, kwargs, forecast, pure=False)
            try:
                indexes[lookup] = future.result()
            finally:
                future.release()
        return indexes[lookup]

    for node, attrs in dag.nodes(data=True):
        if attrs["task_type"] != "pair_data":
            continue
        parents = list(dag.predecessors(node))
        if len(parents) != 2 or any(dag.nodes[parent]["task_type"] != "load_data" for parent in parents):
            raise ValueError(f"Bounded pairing {node!r} requires one model and one observation dataset as inputs.")
        options = attrs["kwargs"]
        if "time_tolerance" not in options or options["time_tolerance"] is None:
            raise ValueError(f"Bounded pairing {node!r} requires an explicit finite time_tolerance.")
        tolerance = pd.Timedelta(options["time_tolerance"])
        if pd.isna(tolerance) or tolerance < pd.Timedelta(0):
            raise ValueError(f"Invalid time_tolerance for bounded pairing {node!r}.")
        if attrs.get("method") not in {"nearest", "bilinear"} or options.get("merge") is False:
            raise ValueError(f"Bounded pairing {node!r} requires merged nearest or bilinear matching.")
        target = next(parent for parent in parents if dag.nodes[parent]["name"] == attrs["target_name"])
        source = next(parent for parent in parents if parent != target)
        identity = [_input_identity(dag.nodes[parent]) for parent in parents]
        lead = attrs.get("forecast_lead")
        model_time, _, forecast_index = metadata(source, forecast=lead is not None)
        obs_time, moving, _ = metadata(target)
        positions = None
        if lead is not None:
            if moving or options.get("interp_time"):
                raise ValueError(f"Multi-lead pairing {node!r} requires fixed stations and nearest temporal matching.")
            if forecast_index is None:
                raise RuntimeError("Forecast metadata was not loaded for a lead-scoped pairing.")
            positions = _select_forecast_lead(forecast_index, lead)
            model_time = model_time[positions]
        else:
            if model_time.empty or not model_time.is_unique or not model_time.is_monotonic_increasing:
                raise ValueError(f"Bounded pairing {node!r} requires increasing unique model valid times; select a single forecast lead.")
            if not moving and not options.get("interp_time"):
                raise ValueError(f"Bounded pairing {node!r} requires interp_time for observations on a fixed grid.")
        windows = observation_windows(obs_time, limits.window_days)
        if not windows:
            raise ValueError(f"Bounded pairing {node!r} has no observation times.")
        graph.remove_edges_from((parent, node) for parent in parents)
        graph.nodes[node]["task_type"] = "open_windows"
        for i, (start, stop) in enumerate(windows):
            key = f"{node}/window/{i}"
            matcher = "observation-window-v1" if lead is None else "monet-nearest-lead-v1"
            checkpoint = Checkpoint.for_inputs(root, [matcher, __version__, node, attrs, identity, start, stop])
            window_positions = None
            if positions is not None:
                left = max(0, model_time.searchsorted(start - tolerance, side="left") - 1)
                right = min(len(model_time), model_time.searchsorted(stop + tolerance, side="right") + 1)
                window_positions = positions[left:right]
            by_pair[node].append((key, start, stop, checkpoint, tolerance, window_positions))

    if not by_pair:
        raise ValueError("execution.bounded_run requires at least one supported pairing.")

    # Interleave windows from distinct observations instead of enqueueing an
    # entire year for the first dataset before the second gets a slot.
    for column in zip_longest(*by_pair.values()):
        for node, entry in zip(by_pair, column, strict=True):
            if entry is None:
                continue
            key, start, stop, checkpoint, tolerance, positions = entry
            graph.add_node(
                key,
                task_type="pair_window",
                pairing=node,
                window=(start, stop),
                checkpoint=checkpoint,
                tolerance=tolerance,
                forecast_positions=positions,
            )
            graph.add_edges_from((parent, key) for parent in dag.predecessors(node))
            graph.add_edge(key, node)

    phases: dict[str, tuple[str, Path]] = {}
    owners: dict[str, str | None] = {}
    outstanding: dict[str, str] = {}
    stats_pending: set[str] = set()
    skipped: set[str] = set()
    exports: dict[str, tuple[Path, Path, bool]] = {}
    workers = client.scheduler_info(n_workers=-1)["workers"]
    worker_slot = {WORKER_SLOT: 1} if workers and all(w.get("resources", {}).get(WORKER_SLOT, 0) >= 1 for w in workers.values()) else None

    def start_task(node: str, parents: list[Future]) -> Future:
        attrs = graph.nodes[node]
        key = f"mdt-{run_id}-{node}"
        kind = attrs["task_type"]
        if any(parent in skipped for parent in graph.predecessors(node)):
            skipped.add(node)
            logger.info("Skipping %s because a lead-scoped input has no matches.", node)
            return client.submit(type(None), key=key)
        if kind == "open_windows":
            by_key = dict(zip(graph.predecessors(node), parents, strict=True))
            paths = [by_key[entry[0]] for entry in by_pair[node]]
            if attrs.get("forecast_lead") is not None:
                # Only store paths cross the driver. Check time dimension sizes
                # from lightweight metadata before launching consumers.
                count = 0
                for path in client.gather(paths):
                    with xr.open_zarr(Path(path) / "data.zarr", chunks=None, create_default_indexes=False) as ds:
                        count += ds.sizes["time"]
                if count == 0:
                    skipped.add(node)
                    logger.info("%s: 0 observation time rows matched; skipping its outputs.", node)
                    return client.submit(type(None), key=key)
            return client.submit(_open_windows, *paths, key=key)
        if kind == "pair_window":
            checkpoint = attrs["checkpoint"]
            existing = checkpoint.open()
            if existing is not None:
                existing.close()
                return client.submit(str, checkpoint.path, key=key)
            attempt = checkpoint.new_attempt()
            phases[node] = ("prepare", attempt)
            outstanding[node] = str(attempt)
            pairing = attrs["pairing"]
            parent_ids = list(graph.predecessors(node))
            task, kwargs = task_call(dag.nodes[pairing], parent_ids, dict(zip(parent_ids, parents, strict=True)), dag)
            return client.submit(
                _prepare_owned_window,
                task,
                kwargs,
                *attrs["window"],
                attrs["tolerance"],
                attempt,
                attrs["forecast_positions"],
                key=key,
                resources=worker_slot,
            )
        parent_ids = list(graph.predecessors(node))
        task, kwargs = task_call(attrs, parent_ids, dict(zip(parent_ids, parents, strict=True)), graph)
        if kind == "compute_statistics" and attrs.get("forecast_lead") is not None:
            kwargs["kwargs"] = {**kwargs["kwargs"], "include_sample_count": True}
        if kind == "compute_statistics" and _supports_lazy_statistics(kwargs):
            stats_pending.add(node)
            return client.submit(_statistics_graph, task, kwargs, key=key, resources=worker_slot)
        if kind == "save_data" and _can_stream_zarr(kwargs):
            target = Path(kwargs["url"]).resolve()
            target.parent.mkdir(parents=True, exist_ok=True)
            attempt = Path(mkdtemp(prefix=f".{target.name}.mdt-", dir=target.parent))
            exports[node] = (attempt, target, False)
            return client.submit(_prepare_zarr_export, task, kwargs, budget, node, attempt, key=key, resources=worker_slot)
        if kind in {"compute_statistics", "generate_plot", "save_data", "calculate_reduction"}:
            discard = kind == "generate_plot" and not graph.out_degree(node) and bool(kwargs["kwargs"].get("savename"))
            return client.submit(_run_consumer, task, kwargs, budget, node, discard_figures=discard, key=key, resources=worker_slot)
        return client.submit(task, key=key, **kwargs)

    def advance(node: str, future: Future) -> Future | None:
        if node in stats_pending:
            stats_pending.remove(node)
            return cast("Future", client.compute(future.result(), priority=2))
        if node in exports:
            attempt, target, writing = exports[node]
            if not writing:
                write = future.result()
                if write is not None:
                    exports[node] = (attempt, target, True)
                    return cast("Future", client.compute(write))
            else:
                _publish_zarr_export(attempt, target)
            shutil.rmtree(attempt, ignore_errors=True)
            del exports[node]
            return client.submit(type(None), pure=False) if writing else None
        if node not in phases:
            outstanding.pop(node, None)
            return None
        phase, attempt = phases.pop(node)
        if phase == "prepare":
            write_graph, owners[node] = future.result()
            phases[node] = ("write", attempt)
            return cast("Future", client.compute(write_graph, priority=1))
        # The write has completed. Publish from shared storage without a
        # dependency on the write future or the worker that owns the weights.
        checkpoint = graph.nodes[node]["checkpoint"]
        checkpoint.publish(attempt)
        _cleanup_published_window(client, attempt, owners.pop(node))
        return client.submit(str, checkpoint.path, pure=False)

    peaks: dict[str, int] = {}
    logger.info("Bounded run limits: %s", limits)
    try:
        results = execute_graph(client, graph, limits, start_task, peaks, advance)
    finally:
        for attempt, _, _ in exports.values():
            if not (attempt / "previous.zarr").exists():
                shutil.rmtree(attempt, ignore_errors=True)
        if outstanding:
            try:
                client.run(_cleanup_windows, list(outstanding.values()))
            except Exception:
                logger.warning("Could not close unfinished pairing windows", exc_info=True)
    logger.info("Bounded run peak concurrency: %s", peaks)
    return {node: "skipped" if node in skipped else results[node] for node in dag}
