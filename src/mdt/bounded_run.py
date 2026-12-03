"""Bounded scheduling and durable lazy pairing for fixed Dask allocations."""

from __future__ import annotations

import hashlib
import json
import logging
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import pandas as pd
import xarray as xr

if TYPE_CHECKING:
    from collections.abc import Callable

    import networkx as nx
    from distributed import Client, Future

logger = logging.getLogger(__name__)
WORKER_SLOT = "MDT_PIPELINE"


@dataclass(frozen=True)
class RunLimits:
    """Run-wide limits for independent pairing and consumer pipelines."""

    window_days: int
    max_live_windows: int
    max_pairings: int
    max_statistics: int
    max_plots: int
    checkpoint_dir: str

    @classmethod
    def from_config(cls, config: Any) -> RunLimits:
        """Validate the opt-in bounded execution configuration."""
        defaults = {"window_days": 7, "max_live_windows": 2, "max_pairings": 2, "max_statistics": 2, "max_plots": 1}
        if not isinstance(config, dict) or set(config) - (defaults.keys() | {"checkpoint_dir"}):
            raise ValueError("execution.bounded_run must be a mapping of documented settings.")
        values = {name: config.get(name, default) for name, default in defaults.items()}
        for name, value in values.items():
            if type(value) is not int or value < 1:
                raise ValueError(f"execution.bounded_run.{name} must be a positive integer.")
        path = config.get("checkpoint_dir")
        if not isinstance(path, str) or not path.strip() or "://" in path:
            raise ValueError("execution.bounded_run.checkpoint_dir must be a shared filesystem path.")
        return cls(**values, checkpoint_dir=path)


def observation_windows(index: pd.DatetimeIndex, days: int) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Return half-open observation windows with at least one observation."""
    if index.hasnans:
        raise ValueError("Bounded pairing requires valid observation times.")
    width = pd.Timedelta(days=days)
    starts = index.floor(width).unique().sort_values()
    return [(start, start + width) for start in starts]


def zarr_write_options(data: xr.Dataset | xr.DataArray, options: dict[str, Any]) -> dict[str, Any]:
    """Choose storage chunks for irregular lazy inputs while preserving caller encodings."""
    if isinstance(data, xr.Dataset):
        dataset = data
    else:
        name = data.name if data.name is not None and data.name not in data.coords else "__xarray_dataarray_variable__"
        dataset = data.to_dataset(name=name)
    encoding = {name: dict(settings) for name, settings in (options.get("encoding") or {}).items()}
    for name, variable in dataset.variables.items():
        if variable.chunks and any(len(set(dim[:-1])) > 1 or dim[-1] > dim[0] for dim in variable.chunks if len(dim) > 1):
            # Zarr cannot infer storage chunks from a concat of window chunks.
            # Keep the largest existing extent rather than coalescing a dimension.
            encoding.setdefault(name, {}).setdefault("chunks", tuple(max(1, max(dim)) for dim in variable.chunks))
    return {"align_chunks": True, **options, "encoding": encoding}


@dataclass(frozen=True)
class Checkpoint:
    """Publish one complete window with an atomic directory rename."""

    root: Path
    key: str

    @classmethod
    def for_inputs(cls, root: Path, identity: Any) -> Checkpoint:
        """Key a window by the prepared inputs and the pairing operation."""
        digest = hashlib.sha256(json.dumps(identity, sort_keys=True, default=str).encode()).hexdigest()
        return cls(root, digest)

    @property
    def path(self) -> Path:
        """Published store directory for this key."""
        return self.root / self.key

    def open(self) -> xr.Dataset | None:
        """Open only a published checkpoint."""
        marker = self.path / "complete.json"
        if not marker.is_file() or not (self.path / "data.zarr").is_dir():
            return None
        if json.loads(marker.read_text()).get("key") != self.key:
            raise ValueError(f"Invalid pairing checkpoint marker: {marker}")
        return cast(xr.Dataset, xr.open_zarr(self.path / "data.zarr", chunks={}))

    def new_attempt(self) -> Path:
        """Create an unpublished directory on the same filesystem."""
        from tempfile import mkdtemp

        self.root.mkdir(parents=True, exist_ok=True)
        return Path(mkdtemp(prefix=f".{self.key}.", dir=self.root))

    @staticmethod
    def prepare_write(data: xr.Dataset, attempt: Path) -> Any:
        """Build the lazy write graph without moving dataset payloads to the client."""
        data = data.drop_encoding()
        if any(not hasattr(var.data, "__dask_graph__") and var.nbytes > 1024**2 for var in data.variables.values()):
            raise ValueError("A pairing backend returned a large eager array; use a lazy pairing method or a smaller window.")
        # Slices and concat can leave uneven Dask chunks. Align writes so
        # each storage chunk is written by exactly one task.
        return data.to_zarr(attempt / "data.zarr", compute=False, mode="w", **zarr_write_options(data, {"zarr_format": 2}))

    def publish(self, attempt: Path) -> None:
        """Make a fully written window visible to readers."""
        import shutil

        (attempt / "complete.json").write_text(json.dumps({"key": self.key}))
        try:
            attempt.rename(self.path)
        except OSError:
            existing = self.open()
            if existing is None:
                raise
            existing.close()
            shutil.rmtree(attempt)


def execute_graph(
    client: Client,
    graph: nx.DiGraph,
    limits: RunLimits,
    start: Callable[[str, list[Future]], Future],
    peaks: dict[str, int],
    advance: Callable[[str, Future], Future | None] | None = None,
) -> dict[str, str]:
    """Admit ready tasks and retain each stage slot until its final future finishes."""
    from distributed import as_completed

    workers = len(client.scheduler_info(n_workers=-1)["workers"])
    if not workers:
        raise RuntimeError("Bounded execution requires a registered Dask worker.")
    caps = {
        "pair_window": min(workers, limits.max_pairings, limits.max_live_windows),
        "compute_statistics": min(workers, limits.max_statistics),
        "generate_plot": min(workers, limits.max_plots),
        "save_data": 1,
    }
    active: Counter[str] = Counter()
    ready = [node for node in graph if not graph.in_degree(node)]
    remaining = dict(graph.in_degree())
    consumers = dict(graph.out_degree())
    outputs: dict[str, Future] = {}
    results: dict[str, str] = {}
    pending: dict[Future, str] = {}
    completed = as_completed(loop=client.loop)

    def stage(node: str) -> str:
        return str(graph.nodes[node]["task_type"])

    def priority(node: str) -> int:
        return 1 if stage(node) == "pair_window" else 0

    try:
        while ready or pending:
            for node in sorted(ready, key=priority):
                kind = stage(node)
                if active[kind] >= caps.get(kind, workers) or len(pending) >= workers:
                    continue
                future = start(node, [outputs[parent] for parent in graph.predecessors(node)])
                pending[future] = node
                completed.add(future)
                active[kind] += 1
                peaks[kind] = max(peaks.get(kind, 0), active[kind])
                ready.remove(node)
                for parent in graph.predecessors(node):
                    consumers[parent] -= 1
                    if not consumers[parent]:
                        outputs.pop(parent).release()
            if not pending:
                raise RuntimeError("No bounded Dask tasks can make progress.")
            future = next(completed)
            node = pending.pop(future)
            try:
                if future.status != "finished":
                    future.result()
                continuation = advance(node, future) if advance is not None else None
            except Exception as exc:
                raise RuntimeError(f"Bounded Dask task {node!r} failed: {exc}") from exc
            if continuation is not None:
                future.release()
                pending[continuation] = node
                completed.add(continuation)
                continue

            active[stage(node)] -= 1
            results[node] = "finished"
            if consumers[node]:
                outputs[node] = future
            else:
                future.release()
            for child in graph.successors(node):
                remaining[child] -= 1
                if not remaining[child]:
                    ready.append(child)
    finally:
        for future in (*pending, *outputs.values()):
            future.release()
    return results
