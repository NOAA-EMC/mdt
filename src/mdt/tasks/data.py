import json
import logging
import operator
import os
import threading
from collections.abc import Hashable
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator

import numpy as np
import pandas as pd
import xarray as xr

from mdt.utils import update_history

logger = logging.getLogger(__name__)
_ICECHUNK_ENV_LOCK = threading.RLock()


@contextmanager
def _icechunk_retry_environment(max_attempts: int) -> Iterator[None]:
    """Set Icechunk's AWS retry setting temporarily and restore the process environment."""
    with _ICECHUNK_ENV_LOCK:
        old_value = os.environ.get("AWS_MAX_ATTEMPTS")
        os.environ["AWS_MAX_ATTEMPTS"] = str(max_attempts)
        try:
            yield
        finally:
            if old_value is None:
                os.environ.pop("AWS_MAX_ATTEMPTS", None)
            else:
                os.environ["AWS_MAX_ATTEMPTS"] = old_value


def _is_unsupported_keyword_type_error(error: TypeError) -> bool:
    message = str(error).lower()
    return "unexpected keyword argument" in message or "takes no keyword arguments" in message


def _load_generic_gridded(name: str, kwargs: Dict[str, Any]) -> xr.Dataset:
    """Generic gridded NetCDF ingestion with validation (FR-024).

    For sources without a native reader (CERES-class radiation): open
    user-provided files with xarray, then validate that a time coordinate,
    spatial coordinates, and at least one requested radiation variable are
    present. Missing items are named in the error — never a silent empty
    evaluation.
    """
    files = kwargs.get("files")
    if not files:
        from mdt.families import CERES_GAP_MESSAGE

        raise ValueError(f"Dataset '{name}': {CERES_GAP_MESSAGE}")
    patterns = [files] if isinstance(files, (str, os.PathLike)) else list(files)
    expanded: list[str] = []
    for item in patterns:
        p = Path(item).expanduser()
        matches = sorted(str(m) for m in Path(p.anchor or ".").glob(str(p.relative_to(p.anchor) if p.is_absolute() else p)))
        expanded.extend(matches if matches else ([str(p)] if p.is_file() else []))
    expanded = sorted(dict.fromkeys(expanded))
    if not expanded:
        raise FileNotFoundError(f"Dataset '{name}': no files found matching {files!r}.")

    open_kwargs = {k: v for k, v in kwargs.items() if k in {"engine", "chunks", "combine", "concat_dim", "decode_times", "parallel"}}
    if len(expanded) == 1:
        ds = xr.open_dataset(expanded[0], **{k: v for k, v in open_kwargs.items() if k not in {"combine", "concat_dim", "parallel"}})
    else:
        ds = xr.open_mfdataset(expanded, combine=open_kwargs.pop("combine", "by_coords"), **open_kwargs)

    missing: list[str] = []
    if "time" not in ds.coords and "time" not in ds.dims:
        missing.append("time coordinate")
    if not any(c in ds.coords for c in ("lat", "latitude", "y")) or not any(c in ds.coords for c in ("lon", "longitude", "x")):
        missing.append("spatial coordinates (lat/lon)")
    variables = kwargs.get("variables")
    if variables:
        wanted = [variables] if isinstance(variables, str) else list(variables)
        absent = [v for v in wanted if v not in ds.data_vars]
        if absent:
            missing.append(f"requested radiation variable(s) {absent}")
    elif not ds.data_vars:
        missing.append("any data variables")
    if missing:
        available = sorted(ds.data_vars)[:12]
        ds.close()
        raise ValueError(f"Dataset '{name}': generic gridded file(s) missing {', '.join(missing)}. Available variables: {available}")
    logger.info("Generic gridded load '%s': %d file(s), vars=%s", name, len(expanded), list(ds.data_vars)[:8])
    return ds


def _expand_local_grib_files(kwargs: Dict[str, Any], dataset_type: str, name: str) -> Dict[str, Any]:
    """Resolve local GRIB file patterns before handing them to MonetIO.

    MonetIO readers often use globbing internally, but expansion here gives
    deterministic input order and an early, useful error for typos or empty
    date ranges. Remote paths and non-GRIB readers are left untouched.
    """
    if dataset_type not in {"gefs", "gfs", "ncep_grib"} or "files" not in kwargs:
        return kwargs

    raw_files = kwargs["files"]
    patterns = [raw_files] if isinstance(raw_files, (str, os.PathLike)) else list(raw_files) if isinstance(raw_files, (list, tuple)) else []
    if not patterns or any(str(item).startswith(("s3://", "http://", "https://")) for item in patterns):
        return kwargs

    expanded: list[str] = []
    for item in patterns:
        path_pattern = Path(item).expanduser()
        root = Path(path_pattern.anchor) if path_pattern.is_absolute() else Path()
        relative_pattern = path_pattern.relative_to(path_pattern.anchor) if path_pattern.is_absolute() else path_pattern
        matches = [str(path) for path in root.glob(str(relative_pattern))]
        literal_path = str(path_pattern)
        if len(matches) == 1 and Path(matches[0]).is_dir():
            matches = [
                str(path) for path in Path(matches[0]).rglob("*") if path.is_file() and path.suffix.lower() in {".grb", ".grib", ".grb2", ".grib2"}
            ]
        if not matches and path_pattern.is_file():
            matches = [literal_path]
        expanded.extend(path for path in matches if Path(path).is_file())

    files = sorted(dict.fromkeys(str(Path(path).resolve()) for path in expanded))
    if not files:
        raise FileNotFoundError(
            f"No local GRIB2 files found for dataset '{name}' using files={raw_files!r}. Check the path pattern and date range."
        )

    result = dict(kwargs)
    result["files"] = files
    if len(files) > 1 and result.get("preprocess") is None:
        # Per-file GRIB scans expose forecast times as scalar coordinates.
        # Give each file a canonical time dimension coordinate before the
        # driver concatenates them, otherwise the per-sample times collapse
        # to the first file's value (coords="minimal") and `time` is left
        # without an index. User-supplied preprocess hooks stay untouched.
        result["preprocess"] = _grib_forecast_time_preprocess
    logger.info("Resolved %d local GRIB input file(s) for '%s'.", len(files), name)
    return result


def _grib_forecast_time_preprocess(ds: xr.Dataset) -> xr.Dataset:
    """Promote scalar CF forecast-time coordinates before multi-file concatenation.

    GRIB messages read through grib2io carry ``refDate`` / ``leadTime`` /
    ``validDate`` as scalar coordinates. Concatenating per-file datasets along
    ``time`` with ``coords="minimal"`` keeps only the first file's scalar value,
    losing every other sample's valid time. Attaching the forecast coordinates
    to a singleton ``time`` dimension here lets the driver's nested concat build
    a real time index. Dimension coordinates survive concatenation even though
    non-index coordinate attrs do not.
    """
    if "time" in ds.dims:
        return ds
    roles = {
        "time": "valid_time",
        "forecast_reference_time": "forecast_reference_time",
        "forecast_period": "lead_time",
    }
    updates: dict[str, tuple[str, np.ndarray]] = {}
    attrs: dict[str, dict] = {}
    for _coord_name, variable in ds.coords.items():
        canonical = roles.get(variable.attrs.get("standard_name"))
        if canonical is None or variable.ndim != 0 or variable.dtype.kind not in ("M", "m"):
            continue
        updates[canonical] = ("time", np.atleast_1d(variable.values))
        attrs[canonical] = dict(variable.attrs)
    if not updates:
        return ds
    # A pre-existing scalar `time` coordinate (e.g. a reader's reference time)
    # would conflict with the new time dimension coordinate; the CF-described
    # forecast coordinates promoted above carry the same information.
    if "time" in ds.coords and ds["time"].ndim == 0:
        ds = ds.drop_vars("time")
    # Index coordinates survive concatenation (non-index coordinate attrs do
    # not), so give the new sample axis a real datetime index. Without a
    # CF-described valid time, fall back to the reference time when present.
    # The index must be assigned atomically with the other coordinates: a
    # separate assign_coords would align against the dataset's default index.
    if "valid_time" in updates:
        time_values = updates["valid_time"][1]
    elif "forecast_reference_time" in updates:
        time_values = updates["forecast_reference_time"][1]
    else:
        return ds
    updates["time"] = pd.Index(time_values, name="time")
    ds = ds.assign_coords(updates)
    for canonical, coord_attrs in attrs.items():
        ds[canonical].attrs.update(coord_attrs)
    return ds


def _unsupported_option_name(error: BaseException) -> str | None:
    """Extract the option name a reader or storage backend rejected, if any.

    A reader-namespace keyword that the reader does not consume leaks into the
    storage backend (grib2io/h5netcdf), surfacing in one of two shapes: monetio's
    ``OptionUnsupportedError`` (carrying ``.option`` / "does not support option
    'X'") or the backend's own ``TypeError`` ("... unexpected keyword argument
    'X'"). Returning the offending name lets the caller drop just that option and
    retry, instead of failing the whole workflow or hardcoding option names.
    """
    option = getattr(error, "option", None)
    if isinstance(option, str) and option:
        return option

    import re

    message = str(error)
    for pattern in (r"unexpected keyword argument '([^']+)'", r"does not support option '([^']+)'"):
        match = re.search(pattern, message)
        if match:
            return match.group(1)
    return None


def _resolve_reader_class(dataset_type: str) -> Any:
    """Resolve reader classes across modern and registry-based MonetIO versions."""
    import importlib

    import monetio
    from monetio.readers.base import READER_REGISTRY

    name = dataset_type
    try:
        from monetio._lazy import import_reader
        from monetio._manifest import resolve
    except ImportError:
        modules = getattr(monetio, "_READER_MODULES", {})
        module = modules.get(name) if isinstance(modules, dict) else None
        if name not in READER_REGISTRY and module:
            importlib.import_module(module, "monetio")
    else:
        spec = resolve(dataset_type)
        name = spec.name
        import_reader(dataset_type)
    return READER_REGISTRY.get(name) or READER_REGISTRY.get(dataset_type)


def _reader_accepts_as_xarray(dataset_type: str) -> bool:
    """Return True when the monetio reader for ``dataset_type`` declares ``as_xarray``.

    ``as_xarray`` is only meaningful for tabular (point) readers backed by
    ``PandasDriver``, where it selects an xarray return instead of a DataFrame.
    Gridded readers use ``XarrayDriver``, which has no such option: forwarding it
    reaches ``xr.open_dataset`` and raises ``OptionUnsupportedError``. Instead of
    assuming by name, inspect the resolved reader's ``open_dataset`` signature and
    only inject the option when the reader actually accepts it. When the reader
    cannot be resolved, preserve the previous behavior (assume it is accepted).
    """
    import inspect

    try:
        reader_cls = _resolve_reader_class(dataset_type)
    except Exception:
        logger.debug("Could not resolve reader for '%s'; assuming as_xarray is accepted.", dataset_type)
        return True

    if reader_cls is None:
        return True

    try:
        parameters = inspect.signature(reader_cls.open_dataset).parameters
    except (TypeError, ValueError):
        return True

    return "as_xarray" in parameters


# Options that only gridded readers (XarrayDriver) understand; tabular readers
# reject every one of them (see monetio PointReader._reject_virtualizarr).
_VIRTUALIZARR_OPTIONS = frozenset(
    {
        "use_virtualizarr",
        "virtualizarr_file",
        "virtualizarr_parser",
        "virtualizarr_backend",
        "icechunk_repo",
        "use_icechunk",
        "icechunk_url",
    }
)


def _is_virtualizarr_rejection(error: BaseException) -> bool:
    """True when a reader refused a VirtualiZarr/Icechunk ingestion option."""
    if getattr(error, "option", None) in _VIRTUALIZARR_OPTIONS:
        return True
    message = str(error).lower()
    return "virtualizarr" in message or "icechunk" in message


def _reader_supports_virtualizarr(dataset_type: str) -> bool:
    """Return True when the monetio reader for ``dataset_type`` supports VirtualiZarr ingestion.

    VirtualiZarr/Icechunk ingestion writes virtual references for chunked gridded
    formats (NetCDF/HDF5/GRIB). There is nothing to virtualize in a flat tabular
    file, so point (tabular) readers backed by ``PandasDriver`` reject every
    virtualization option. Only gridded readers (``GriddedReader``/``XarrayDriver``)
    accept them. Inspect the resolved reader's base class rather than assuming by
    name. When the reader cannot be resolved, preserve the previous behavior
    (assume ingestion is supported).
    """
    try:
        from monetio.readers.base import GriddedReader

        reader_cls = _resolve_reader_class(dataset_type)
    except Exception:
        logger.debug("Could not resolve reader for '%s'; assuming VirtualiZarr is supported.", dataset_type)
        return True

    # Only a real reader class reveals the family. Anything else (None, or a
    # MagicMock from a test that stubs the monetio module) leaves the previous
    # behavior intact by assuming ingestion is supported.
    if not isinstance(reader_cls, type):
        return True

    return issubclass(reader_cls, GriddedReader)


def _time_role(ds: xr.Dataset, configured: Any, standard_name: str, exclude: set[Hashable] | None = None) -> Hashable | None:
    """Resolve one time coordinate from explicit policy or CF metadata."""
    candidates = [configured] if isinstance(configured, str) else list(configured or [])
    candidates.extend(name for name, var in ds.variables.items() if var.attrs.get("standard_name") == standard_name)
    # An existing canonical coordinate wins over alias discovery: it avoids
    # rename collisions and prevents a stale scalar alias (e.g. a GRIB file's
    # validDate collapsed by multi-file concatenation) from shadowing the
    # per-sample canonical coordinate built during preprocessing.
    canonical = {"time": "valid_time", "forecast_reference_time": "forecast_reference_time", "forecast_period": "lead_time"}.get(standard_name)
    if canonical and canonical in ds.variables:
        candidates.insert(0, canonical)
    incompatible = {
        "time": {"forecast_reference_time", "forecast_period"},
        "forecast_reference_time": {"time", "forecast_period"},
        "forecast_period": {"time", "forecast_reference_time"},
    }.get(standard_name, set())
    exclude = exclude or set()
    return next(
        (
            name
            for name in candidates
            if (name in ds.variables or name in ds.dims)
            and name not in exclude
            and ds.variables.get(name, xr.DataArray()).attrs.get("standard_name") not in incompatible
        ),
        None,
    )


def _time_delta(step: xr.DataArray) -> xr.DataArray:
    """Convert numeric or timedelta forecast periods to timedeltas."""
    if np.issubdtype(step.dtype, np.timedelta64):
        return step
    if np.issubdtype(step.dtype, np.number):
        units = str(step.attrs.get("units", "h")).lower()
        aliases = {"hour": "h", "hours": "h", "hr": "h", "hrs": "h", "minute": "m", "minutes": "m", "second": "s", "seconds": "s"}
        unit: Any = aliases.get(units, units)
        values = pd.to_timedelta(step.values, unit=unit)
        return xr.DataArray(values, dims=step.dims, coords=step.coords)
    values = pd.to_timedelta(step.values)
    return xr.DataArray(values, dims=step.dims, coords=step.coords)


def _annotate_netcdf_forecast(ds: xr.Dataset, path: Path, reference: np.datetime64, policy: dict[str, Any]) -> xr.Dataset:
    """Attach one initialization to the decoded valid times in a file."""
    valid_name = _time_role(ds, policy.get("valid_time"), "time") or "time"
    valid = ds.get(valid_name)
    if (
        valid is None
        or valid.dtype.kind != "M"
        or valid.ndim > 1
        or not valid.size
        or valid.attrs.get("standard_name") in {"forecast_reference_time", "forecast_period"}
    ):
        raise ValueError(f"NetCDF file '{path}' requires a scalar or one-dimensional CF-decoded valid time for forecast_manifest.")
    times = np.atleast_1d(valid.values)
    if np.isnat(times).any():
        raise ValueError(f"NetCDF file '{path}' has missing valid times.")
    leads = times - reference
    if (leads < np.timedelta64(0, "s")).any():
        raise ValueError(f"NetCDF file '{path}' contains a valid time before its forecast initialization.")

    references = np.full(times.shape, reference)
    roles = (
        ("forecast_reference_time", "forecast_reference_time", {"reference_time"}, references),
        ("lead_time", "forecast_period", {"forecast_period"}, leads),
    )
    for canonical, standard_name, aliases, expected in roles:
        configured = policy.get(canonical) or []
        aliases.update([configured] if isinstance(configured, str) else configured)
        aliases.add(canonical)
        for variable, value in ds.variables.items():
            if variable not in aliases and value.attrs.get("standard_name") != standard_name:
                continue
            try:
                actual = _time_delta(ds[variable]).values if canonical == "lead_time" else value.values
                matches = value.dims in ((), valid.dims) and bool(np.all(actual == expected))
            except (TypeError, ValueError):
                matches = False
            if not matches:
                raise ValueError(f"NetCDF file '{path}' has forecast metadata conflicting with forecast_manifest in '{variable}'.")

    attrs = dict(valid.attrs)
    if not valid.dims and "time" not in ds.dims:
        if valid_name == "time":
            ds = ds.drop_vars("time")
        ds = ds.expand_dims(time=times)
    elif valid.dims and valid.dims != ("time",):
        if "time" in ds.dims:
            raise ValueError(f"NetCDF file '{path}' has an ambiguous valid-time dimension.")
        ds = ds.rename_dims({valid.dims[0]: "time"})
    if ds.sizes.get("time") != len(times):
        raise ValueError(f"NetCDF file '{path}' has an ambiguous valid-time dimension.")

    # Replace equivalent source aliases with one canonical representation so
    # scalar aliases cannot conflict when neighboring cycles are concatenated.
    redundant = {
        variable
        for canonical, standard_name, aliases, _ in roles
        for variable, value in ds.variables.items()
        if variable != canonical and (variable in aliases or value.attrs.get("standard_name") == standard_name)
    }
    ds = ds.drop_vars(redundant)
    return ds.assign_coords(
        time=("time", times, attrs),
        valid_time=("time", times, {**attrs, "standard_name": "time"}),
        forecast_reference_time=("time", references, {"standard_name": "forecast_reference_time"}),
        lead_time=("time", leads, {"standard_name": "forecast_period"}),
    )


def _load_netcdf_forecast(name: str, kwargs: dict[str, Any], policy: dict[str, Any]) -> xr.Dataset:
    """Read a workflow's local CF NetCDF inputs and concatenate forecast samples."""
    manifest = Path(kwargs["forecast_manifest"]).expanduser().absolute()
    try:
        entries = json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"Dataset '{name}': cannot read forecast_manifest '{manifest}': {exc}") from exc
    if not isinstance(entries, dict):
        raise ValueError(f"Dataset '{name}': forecast_manifest must map local file paths to forecast metadata.")

    references: dict[Path, np.datetime64] = {}
    for filename, metadata in entries.items():
        path = (manifest.parent / Path(filename).expanduser()).resolve()
        raw_reference = metadata.get("forecast_reference_time") if isinstance(metadata, dict) else None
        try:
            timestamp = pd.Timestamp(raw_reference) if isinstance(raw_reference, str) else pd.NaT
            if pd.isna(timestamp) or timestamp.tzinfo is None or timestamp.utcoffset() != pd.Timedelta(0):
                raise ValueError("expected UTC timezone")
            reference = timestamp.tz_localize(None).to_datetime64()
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"Dataset '{name}': forecast_manifest entry '{filename}' requires a UTC forecast_reference_time.") from exc
        if path in references and references[path] != reference:
            raise ValueError(f"Dataset '{name}': forecast_manifest has conflicting entries for '{path}'.")
        references[path] = reference

    files = kwargs.get("files")
    if not files:
        raise ValueError(f"Dataset '{name}': forecast_manifest requires local NetCDF paths in 'files'.")
    patterns = [files] if isinstance(files, (str, os.PathLike)) else files
    paths: set[Path] = set()
    for pattern in patterns:
        pattern_path = Path(pattern).expanduser()
        root = Path(pattern_path.anchor or ".")
        relative = pattern_path.relative_to(root) if pattern_path.is_absolute() else pattern_path
        matches = {path.resolve() for path in root.glob(str(relative)) if path.is_file()}
        if not matches:
            raise FileNotFoundError(f"Dataset '{name}': forecast_manifest found no local NetCDF files matching {pattern!r}.")
        paths.update(matches)
    missing = sorted(paths - references.keys())
    if missing:
        raise ValueError(f"Dataset '{name}': forecast_manifest '{manifest}' has no entry for '{missing[0]}'.")

    open_kwargs = {key: kwargs[key] for key in ("engine", "chunks") if key in kwargs}
    if open_kwargs.get("chunks") is None:
        open_kwargs["chunks"] = {}
    with ExitStack() as stack:
        datasets = []
        for path in sorted(paths):
            source = stack.enter_context(xr.open_dataset(path, decode_times=True, **open_kwargs))
            datasets.append(_annotate_netcdf_forecast(source, path, references[path], policy))
        ds = xr.concat(datasets, dim="time", data_vars="minimal", coords="minimal", compat="override", join="exact")
        ds.set_close(stack.pop_all().close)
    return ds


def _promote_time_coordinate(loaded_obj: xr.Dataset, name: str, policy: Dict[str, Any] | None = None) -> xr.Dataset:
    """Normalize declared/CF-described forecast coordinates for pairing.

    Datasets without a declared or CF-identifiable forecast time relationship
    are returned unchanged. ``policy`` may map ``valid_time``,
    ``forecast_reference_time`` and ``lead_time`` to variable names or ordered
    candidate-name lists. No reader-specific variable names are assumed.
    """
    ds = loaded_obj
    policy = policy or {}
    # An indexed datetime `time` dimension coordinate is the canonical sample
    # axis (built per file before multi-file concatenation). It outranks scalar
    # CF aliases such as a GRIB validDate that concatenation collapsed to the
    # first file's value.
    indexed_time = "time" in ds.indexes and ds["time"].dims == ("time",) and ds["time"].dtype.kind == "M"
    valid_name: Hashable | None = "time" if indexed_time else _time_role(ds, policy.get("valid_time"), "time")
    reference_name = _time_role(ds, policy.get("forecast_reference_time"), "forecast_reference_time", {valid_name} if valid_name else None)
    lead_name = _time_role(ds, policy.get("lead_time"), "forecast_period", {n for n in (valid_name, reference_name) if n})

    # Only infer a valid-time alias automatically when both forecast components
    # are identified. A generic coordinate named `time` remains untouched.
    if valid_name is None and reference_name and lead_name:
        valid_name = next((n for n, v in ds.variables.items() if v.attrs.get("standard_name") == "time" and n != reference_name), None)
    if valid_name is None and not (reference_name and lead_name):
        return ds
    if reference_name is None and lead_name is None and (not policy or valid_name == "time"):
        return ds

    for coord in (valid_name, reference_name, lead_name):
        if coord and coord in ds.data_vars:
            ds = ds.set_coords(coord)

    # MonetIO and other readers sometimes expose valid time under `time`.
    # An explicit role mapping resolves that without imposing a reader-specific rule.
    rename = {}
    if (
        reference_name
        and reference_name != valid_name
        and reference_name != "forecast_reference_time"
        and "forecast_reference_time" not in ds.variables
    ):
        rename[reference_name] = "forecast_reference_time"
    if lead_name and lead_name != valid_name and lead_name != "lead_time" and "lead_time" not in ds.variables:
        rename[lead_name] = "lead_time"
    if rename:
        ds = ds.rename(rename)

    if "forecast_reference_time" not in ds and "reference_time" in ds:
        ds = ds.assign_coords(forecast_reference_time=ds["reference_time"])

    if valid_name and valid_name in ds:
        valid = ds[valid_name]
    elif "valid_time" in ds:
        valid = ds["valid_time"]
        valid_name = "valid_time"
    elif "forecast_reference_time" in ds and "lead_time" in ds:
        valid = ds["forecast_reference_time"] + _time_delta(ds["lead_time"])
        ds = ds.assign_coords(valid_time=valid)
        valid_name = "valid_time"
    else:
        return ds

    # Numeric fields are offsets, not absolute datetimes. Do not turn them into
    # epoch timestamps; derive valid time only when both forecast components exist.
    if np.issubdtype(valid.dtype, np.number):
        if "forecast_reference_time" not in ds or "lead_time" not in ds:
            logger.warning("Dataset '%s' has numeric time values without a reference/lead pair; leaving its time axes unchanged.", name)
            return ds
        valid = ds["forecast_reference_time"] + _time_delta(ds["lead_time"])

    if "forecast_reference_time" not in ds and "lead_time" in ds:
        ds = ds.assign_coords(forecast_reference_time=valid - _time_delta(ds["lead_time"]))
    if valid_name != "valid_time" and valid_name in ds:
        ds = ds.assign_coords(valid_time=valid)
        valid = ds["valid_time"]
    elif "valid_time" in ds:
        valid = ds["valid_time"]

    # Free the canonical sample-axis name when a reader uses `time` for valid
    # time on a differently named lead dimension (for example, `step`).
    if valid_name == "time" and "time" in ds.coords and ds["time"].dims != ("time",):
        ds = ds.drop_vars("time")
        valid = ds["valid_time"]

    if valid.ndim == 0:
        scalar_time = pd.to_datetime(valid.values) if np.asarray(valid.values).dtype.kind in ("U", "S") else valid.values
        if "time" in ds.dims:
            # The sample axis already exists (typically concatenated GRIB
            # files). Expanding it again would raise "Dimension time already
            # exists"; fill/overwrite the missing time index instead. Only a
            # single-sample axis can be labeled from one scalar valid time.
            if ds.sizes["time"] != 1:
                logger.warning(
                    "Dataset '%s' has %d records on its time axis but only a scalar valid time; leaving the time index unchanged.",
                    name,
                    ds.sizes["time"],
                )
                return ds
            return ds.assign_coords(time=("time", [scalar_time]))
        return ds.expand_dims(time=[scalar_time])

    forecast_dims = list(valid.dims)
    if forecast_dims != ["time"]:
        ds = ds.stack(time=forecast_dims, create_index=False)
        values = np.asarray(valid.values).reshape(-1)
        time_values = pd.to_datetime(values) if values.dtype.kind in ("U", "S") else values
        ds = ds.assign_coords(time=("time", time_values))
    else:
        ds = ds.assign_coords(time=valid)
    ds = ds.assign_coords(valid_time=ds["time"])
    # Re-assert the sample-axis index: assigning a coordinate can leave the
    # dimension indexed by position rather than by its datetime values.
    if ds["time"].dims == ("time",) and ds["time"].dtype.kind == "M":
        ds = ds.assign_coords(time=pd.Index(ds["time"].values, name="time"))
    logger.info("Normalized declared forecast time coordinates for '%s'.", name)
    return ds


def _coerce_sel_label(coord: xr.DataArray, label: Any) -> Any:
    """Normalize labels against timedelta coordinates.

    Strings like '3 hours' are parsed as timedeltas; plain numbers are
    interpreted as hours, matching the readers' integer ``lead_time`` option.
    """
    if coord.dtype.kind != "m":
        return label

    def _as_timedelta(value: Any) -> Any:
        if isinstance(value, str):
            return pd.to_timedelta(value)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return pd.to_timedelta(value, unit="h")
        return value

    if isinstance(label, slice):
        return slice(_as_timedelta(label.start), _as_timedelta(label.stop), label.step)
    if isinstance(label, (list, tuple)):
        return [_as_timedelta(item) for item in label]
    return _as_timedelta(label)


def _sel_labels(ds: xr.Dataset, labels: Dict[Any, Any]) -> xr.Dataset:
    """Coordinate selection that also works on non-unique forecast indexes.

    Multi-cycle forecast datasets repeat lead times (and can repeat valid
    times), and pandas label indexing then raises ``InvalidIndexError``.
    Selection on such coordinates falls back to value-based masks, which keep
    every record matching the requested labels.
    """
    index_sel: Dict[Any, Any] = {}
    mask_sel: Dict[Any, Any] = {}
    for key, label in labels.items():
        coord = ds[key]
        label = _coerce_sel_label(coord, label)
        index = ds.indexes.get(key)
        non_unique = index is not None and not index.is_unique
        if coord.ndim == 1 and coord.dims == (key,) and non_unique:
            mask_sel[key] = label
        else:
            index_sel[key] = label
    if index_sel:
        try:
            ds = ds.sel(index_sel)
        except (TypeError, KeyError, pd.errors.InvalidIndexError) as error:
            message = str(error)
            if "slice" not in message and "index" not in message.lower():
                raise
            # e.g. a numeric bound against a timedelta index, or a duplicate
            # slice bound: fall back to value masks for these keys as well.
            mask_sel.update(index_sel)
    for key, label in mask_sel.items():
        coord = ds[key]
        if isinstance(label, slice):
            mask = xr.ones_like(coord, dtype=bool)
            if label.start is not None:
                mask = mask & (coord >= label.start)
            if label.stop is not None:
                mask = mask & (coord <= label.stop)
        elif isinstance(label, (list, tuple, np.ndarray, pd.Index)):
            mask = coord.isin(list(label))
        else:
            mask = coord == label
        # The mask lives on the coordinate's dimension (e.g. lead_time(time)),
        # which need not share the coordinate's name.
        if coord.ndim != 1:
            raise ValueError(f"Coordinate selection on multidimensional coordinate '{key}' requires label indexing.")
        ds = ds.isel({coord.dims[0]: mask})
    return ds


def load_data(
    name: str,
    dataset_type: str,
    kwargs: Dict[str, Any],
) -> xr.Dataset | xr.DataArray:
    """
    Unified entry point for loading data via monetio.load.

    Supports standard loading and VirtualiZarr-based ingestion (kerchunk/icechunk).
    If VirtualiZarr parameters cause a TypeError (e.g., old reader version),
    it automatically falls back to standard loading.

    Parameters
    ----------
    name : str
        A user-defined name for this dataset.
    dataset_type : str
        The dataset type/reader name recognized by monetio (e.g., 'cmaq', 'aeronet').
    kwargs : dict
        Keyword arguments passed to monetio.load.

    Returns
    -------
    xarray.Dataset or xarray.DataArray
        The loaded data object.

    Notes
    -----
    Aero Protocol: Ensures that data is loaded lazily where supported.
    """
    logger.info("Loading dataset '%s' of type '%s'", name, dataset_type)

    import monetio

    kwargs = dict(kwargs)
    # Feature 002: the DAG injects the declared family name; it is an MDT
    # option (never forwarded to the reader). Conventions are applied after
    # a fresh retrieval only — prepared stores already carry them.
    family_name = kwargs.pop("family", None)
    # FR-024: CERES-class radiation has no monetio reader; user-provided
    # gridded files load through a generic, validated xarray path.
    use_forecast_manifest = kwargs.get("forecast_manifest") is not None and not kwargs.get("existing_zarr", False)
    if dataset_type == "ceres_local" and not kwargs.get("existing_zarr", False) and not use_forecast_manifest:
        ds = _load_generic_gridded(name, kwargs)
        ds = update_history(ds, f"Loaded '{name}' via generic gridded ingestion (ceres_local).")
        return ds
    if not use_forecast_manifest:
        kwargs = _expand_local_grib_files(kwargs, dataset_type, name)
    time_axis_policy = kwargs.pop("time_axis", None)
    if time_axis_policy is not None and not isinstance(time_axis_policy, dict):
        raise ValueError(f"Dataset '{name}': time_axis must be a mapping of forecast coordinate roles to variable names.")
    # ``as_xarray`` is a tabular/point-reader option (PandasDriver returns an
    # xarray object instead of a DataFrame). Gridded readers use XarrayDriver,
    # which never accepts it and would forward it into xr.open_dataset. Only
    # request it for readers whose open_dataset actually declares the parameter,
    # so the rest of the workflow still never has to branch on a pandas view.
    # Direct existing-store loads never call the reader, so probing its
    # signature here would needlessly import/register it (and, under a mocked
    # monetio in tests, leave a stale registry entry that later collides).
    if not kwargs.get("existing_zarr", False) and not use_forecast_manifest and _reader_accepts_as_xarray(dataset_type):
        kwargs["as_xarray"] = True

    # Extract optional isel / sel dictionary for general dimension subsetting
    isel_dict = kwargs.pop("isel", None)
    sel_dict = kwargs.pop("sel", None)
    rename_dict = kwargs.pop("rename", None)
    scale_dict = kwargs.pop("scale", None)
    offset_dict = kwargs.pop("offset", None)

    def _apply_subsets(loaded_obj: xr.Dataset | xr.DataArray) -> xr.Dataset | xr.DataArray:
        """Apply optional index-based (isel) or coordinate-based (sel) dimension slicing and generic post-processing."""
        if not isinstance(loaded_obj, xr.Dataset):
            return loaded_obj

        # Apply generic variable/coordinate renaming
        if rename_dict is not None and isinstance(rename_dict, dict):
            # Support both list and dataset variables/coordinates
            valid_rename = {k: v for k, v in rename_dict.items() if k in loaded_obj.variables or k in loaded_obj.coords}
            if valid_rename:
                loaded_obj = loaded_obj.rename(valid_rename)
                logger.info("Applied generic renaming on '%s': %s", name, valid_rename)

        # Apply generic variable scaling (multiplication)
        if scale_dict is not None and isinstance(scale_dict, dict):
            for var, factor in scale_dict.items():
                if var in loaded_obj.variables:
                    loaded_obj[var] = loaded_obj[var] * factor
                    logger.info("Applied generic scaling to variable '%s' of '%s' by factor %s", var, name, factor)

        # Apply generic variable offsets (addition/subtraction)
        if offset_dict is not None and isinstance(offset_dict, dict):
            for var, shift in offset_dict.items():
                if var in loaded_obj.variables:
                    loaded_obj[var] = loaded_obj[var] + shift
                    logger.info("Applied generic offset to variable '%s' of '%s' by shift %s", var, name, shift)

        if isel_dict is not None:
            # Safely filter dictionary keys to those actually present in the dataset dimensions
            valid_isel = {k: v for k, v in isel_dict.items() if k in loaded_obj.dims}
            if valid_isel:
                loaded_obj = loaded_obj.isel(valid_isel)
                logger.info("Applied isel subsetting on '%s': %s", name, valid_isel)

        # Positional selection happens once in source layout; coordinate selection
        # uses the normalized time index declared by CF metadata or time_axis.
        loaded_obj = _promote_time_coordinate(loaded_obj, name, time_axis_policy)

        if sel_dict is not None:
            # Safely filter dictionary keys to those actually present in the dataset coordinates/dimensions
            valid_sel = {k: v for k, v in sel_dict.items() if k in loaded_obj.coords or k in loaded_obj.dims}
            if valid_sel:
                loaded_obj = _sel_labels(loaded_obj, valid_sel)
                logger.info("Applied sel subsetting on '%s': %s", name, valid_sel)

        # Dynamically calculate wind speed if U and V wind components are
        # present — GRIDDED MODEL data only (y/x dims). Point observation
        # datasets may carry family-derived u_wind/v_wind; deriving a model-
        # named WSPD variable on them collides with the real model field at
        # pairing and silently compares observations against themselves.
        import numpy as np

        gridded = "y" in loaded_obj.dims and "x" in loaded_obj.dims
        if gridded and "UGRD" in loaded_obj.variables and "VGRD" in loaded_obj.variables:
            if "WSPD_10maboveground" not in loaded_obj.variables:
                loaded_obj["WSPD_10maboveground"] = np.sqrt(loaded_obj["UGRD"] ** 2 + loaded_obj["VGRD"] ** 2)
                loaded_obj["WSPD_10maboveground"].attrs["long_name"] = "Wind Speed"
                loaded_obj["WSPD_10maboveground"].attrs["units"] = "m s-1"
                logger.info("Dynamically calculated 'WSPD_10maboveground' from UGRD and VGRD for '%s'", name)
        elif gridded and "u_wind" in loaded_obj.variables and "v_wind" in loaded_obj.variables:
            if "WSPD_10maboveground" not in loaded_obj.variables:
                loaded_obj["WSPD_10maboveground"] = np.sqrt(loaded_obj["u_wind"] ** 2 + loaded_obj["v_wind"] ** 2)
                loaded_obj["WSPD_10maboveground"].attrs["long_name"] = "Wind Speed"
                loaded_obj["WSPD_10maboveground"].attrs["units"] = "m s-1"
                logger.info("Dynamically calculated 'WSPD_10maboveground' from u_wind and v_wind for '%s'", name)

        if len(loaded_obj.variables) == 0:
            raise ValueError(
                f"Loaded dataset '{name}' is empty (contains 0 variables/dimensions). "
                f"This can happen if the requested date range has no matching files on the server, "
                f"or if filters excluded all variables."
            )

        return loaded_obj

    def _prefer_xarray_result(
        loaded_obj: Any,
    ) -> xr.Dataset | xr.DataArray:
        """Enforce the xarray reader contract at the MonetIO boundary."""
        if isinstance(loaded_obj, (xr.Dataset, xr.DataArray)):
            return loaded_obj
        raise TypeError(
            f"Dataset '{name}' reader '{dataset_type}' returned {type(loaded_obj).__name__} "
            "with as_xarray=True; MDT requires MonetIO to provide xarray objects."
        )

    # Compatibility shim: ICAP config often uses singular `date`, while
    # monetio reader interface expects `dates`.
    if dataset_type == "icap_mme" and "dates" not in kwargs and "date" in kwargs:
        kwargs["dates"] = kwargs.pop("date")

    # Support date-range syntax in YAML without requiring users to enumerate every day.
    # If both start_date and end_date are provided, expand to a daily inclusive list.
    if "start_date" in kwargs and "end_date" in kwargs and "dates" not in kwargs:
        date_freq = kwargs.pop("date_freq", "D")
        start_date = kwargs.pop("start_date")
        end_date = kwargs.pop("end_date")
        date_index = pd.date_range(start=start_date, end=end_date, freq=date_freq)
        if date_index.empty:
            raise ValueError(f"Invalid date range for dataset '{name}': {start_date} -> {end_date}")
        kwargs["dates"] = [d.strftime("%Y-%m-%d") for d in date_index]
        logger.info(
            "Expanded date range for '%s' from %s to %s (freq=%s, n=%d).",
            name,
            start_date,
            end_date,
            date_freq,
            len(kwargs["dates"]),
        )

    def _strip_virtualizarr_kwargs(input_kwargs: Dict[str, Any]) -> Dict[str, Any]:
        vz_keys = [
            "use_virtualizarr",
            "virtualizarr_backend",
            "store_path",
            "icechunk_url",
            "icechunk_repo",
            "use_icechunk",
            "max_scan_attempts",
            "network_timeout",
            "max_concurrent_requests",
            "existing_zarr",
        ]
        return {k: v for k, v in input_kwargs.items() if k not in vz_keys}

    def _normalize_virtualizarr_kwargs(input_kwargs: Dict[str, Any]) -> Dict[str, Any]:
        """Translate MDT kwargs to MonetIO's preferred VirtualiZarr interface."""
        load_kwargs = dict(input_kwargs)
        backend = load_kwargs.get("virtualizarr_backend")

        # MonetIO deprecates explicit backend arg for virtual paths.
        load_kwargs.pop("virtualizarr_backend", None)
        if backend == "icechunk" or load_kwargs.get("use_icechunk", False):
            load_kwargs["use_icechunk"] = True
            load_kwargs["use_virtualizarr"] = True
        elif backend == "kerchunk_json" and "store_path" in load_kwargs:
            load_kwargs["virtualizarr_file"] = load_kwargs["store_path"]

        # MonetIO prefers icechunk_url; keep legacy key support in config.
        if "icechunk_url" not in load_kwargs and "icechunk_repo" in load_kwargs:
            load_kwargs["icechunk_url"] = load_kwargs["icechunk_repo"]
        load_kwargs.pop("icechunk_repo", None)
        return load_kwargs

    # Auto-detect if standard Zarr or Icechunk store is already found on disk
    is_icechunk_check = kwargs.get("use_icechunk", False)
    icechunk_url_check = kwargs.get("icechunk_url") or kwargs.get("icechunk_repo", "")
    store_path_check = kwargs.get("store_path", f"./zarr_stores/{name}/") if not is_icechunk_check else ""

    if not kwargs.get("existing_zarr", False) and not use_forecast_manifest:
        auto_use_existing = False
        if is_icechunk_check and icechunk_url_check and not icechunk_url_check.startswith("s3://"):
            icechunk_path = Path(icechunk_url_check)
            if icechunk_path.is_dir():
                # Verify if it contains icechunk files
                if (icechunk_path / "repo").exists():
                    auto_use_existing = True
        elif not is_icechunk_check and store_path_check:
            store_path = Path(store_path_check)
            if store_path.is_dir():
                # Verify if it contains any zarr metadata files
                if (store_path / "zarr.json").exists() or (store_path / ".zgroup").exists():
                    auto_use_existing = True

        if auto_use_existing:
            # Gather requested dates to check them against the existing store
            requested_dates_str = []
            req_dates = kwargs.get("dates") or kwargs.get("date")
            if req_dates:
                if isinstance(req_dates, str):
                    requested_dates_str = [req_dates]
                elif isinstance(req_dates, (list, tuple)):
                    requested_dates_str = [str(d) for d in req_dates]
                elif isinstance(req_dates, pd.DatetimeIndex):
                    requested_dates_str = [d.strftime("%Y-%m-%d") for d in req_dates]

            try:
                requested_dates_set = {pd.to_datetime(d).date() for d in requested_dates_str}
            except Exception:
                requested_dates_set = set()

            ds_check = None
            if is_icechunk_check:
                try:
                    import icechunk

                    storage = icechunk.local_filesystem_storage(icechunk_url_check)
                    concurrency = kwargs.get("max_concurrent_requests", 4)
                    config = icechunk.RepositoryConfig(max_concurrent_requests=int(concurrency))
                    net_timeout = int(kwargs.get("network_timeout", 60))
                    s3_conf = icechunk.s3_store(
                        anonymous=True,
                        region="us-east-1",
                        network_stream_timeout_seconds=net_timeout,
                    )
                    prefixes = [
                        "s3://noaa-gefs-pds/",
                        "s3://noaa-gfs-bdp-pds/",
                        "s3://noaa-ufs-pds/",
                    ]
                    for prefix in prefixes:
                        container = icechunk.VirtualChunkContainer(
                            url_prefix=prefix,
                            store=s3_conf,
                        )
                        config.set_virtual_chunk_container(container)
                    # Keep saved containers (e.g. local-file file:// refs).
                    saved_containers = icechunk.Repository.open(storage).config.virtual_chunk_containers or {}
                    for container in saved_containers.values():
                        config.set_virtual_chunk_container(container)
                    authorize = {prefix: None for prefix in set(prefixes) | set(saved_containers)}
                    repo = icechunk.Repository.open(
                        storage,
                        config=config,
                        authorize_virtual_chunk_access=authorize,
                    )
                    session = repo.readonly_session(branch="main")
                    ds_check = xr.open_zarr(session.store, consolidated=False)
                except Exception as e:
                    logger.info("Failed to open existing local icechunk store during pre-check: %s. Forcing retrieval.", e)
                    auto_use_existing = False
            else:
                try:
                    ds_check = xr.open_zarr(store_path_check)
                except Exception as e:
                    logger.info("Failed to open existing standard Zarr store during pre-check: %s. Forcing retrieval.", e)
                    auto_use_existing = False

            if auto_use_existing and ds_check is not None:
                try:
                    time_coord = None
                    # First try exact matches in order of preference
                    for candidate in ["time", "valid_time", "dates", "date", "valid_date", "reference_time"]:
                        if candidate in ds_check.coords or candidate in ds_check.dims:
                            time_coord = candidate
                            break

                    # If no exact match, look for any coordinate containing "time" or "date"
                    if time_coord is None:
                        for coord in ds_check.coords:
                            if "time" in str(coord).lower() or "date" in str(coord).lower():
                                time_coord = coord
                                break

                    if time_coord is None:
                        logger.info("No time/date coordinate found in existing store during pre-check. Forcing retrieval.")
                        auto_use_existing = False
                    else:
                        store_times = ds_check[time_coord].values
                        if not isinstance(store_times, (list, tuple, np.ndarray, pd.DatetimeIndex)):
                            store_times = [store_times]

                        store_dates_set = set()
                        for t in store_times:
                            try:
                                store_dates_set.add(pd.to_datetime(t).date())
                            except Exception as e:
                                logger.debug("Skipping unparseable time coordinate value %r in existing store: %s", t, e)

                        if requested_dates_set:
                            missing_dates = requested_dates_set - store_dates_set
                            if missing_dates:
                                logger.info(
                                    "Existing store is missing requested dates: %s. Forcing retrieval.",
                                    sorted(list(missing_dates)),
                                )
                                auto_use_existing = False
                            else:
                                logger.info("All requested dates are present in the existing store.")
                        else:
                            if not store_dates_set:
                                logger.info("Existing store appears to be empty. Forcing retrieval.")
                                auto_use_existing = False
                except Exception as e:
                    logger.info("Error checking dates in existing store: %s. Forcing retrieval.", e)
                    auto_use_existing = False
                finally:
                    try:
                        ds_check.close()
                    except Exception as e:
                        logger.debug("Ignored error while closing the existing-store pre-check dataset: %s", e)

        if auto_use_existing:
            kwargs["existing_zarr"] = True
            logger.info(
                "Auto-detected existing %s store at '%s' with all requested dates. Bypassing monetio reloading.",
                "icechunk" if is_icechunk_check else "zarr",
                icechunk_url_check if is_icechunk_check else store_path_check,
            )

    # 1. Attempt Direct Zarr/Icechunk Loading if existing store is pointed to
    existing_zarr = kwargs.get("existing_zarr", False)
    if existing_zarr:
        backend = "icechunk" if kwargs.get("use_icechunk", False) else kwargs.get("virtualizarr_backend", "zarr")
        store_path = kwargs.get("store_path", f"./zarr_stores/{name}/")
        icechunk_url = kwargs.get("icechunk_url") or kwargs.get("icechunk_repo", "")
        zarr_kwargs = kwargs.get("zarr_kwargs", {})

        logger.info(
            "Loading existing %s store for '%s' from %s",
            backend,
            name,
            icechunk_url if backend == "icechunk" else store_path,
        )

        if backend == "icechunk":
            try:
                import icechunk

                if icechunk_url.startswith("s3://"):
                    parts = icechunk_url[5:].split("/", 1)
                    bucket = parts[0]
                    # Distinct name: `prefix` is already bound as str by the virtual-chunk
                    # container loops elsewhere in this function.
                    s3_prefix = parts[1] if len(parts) > 1 else None
                    storage = icechunk.s3_storage(bucket=bucket, prefix=s3_prefix, region="us-east-1")
                else:
                    storage = icechunk.local_filesystem_storage(icechunk_url)

                # Build high-robustness RepositoryConfig registering S3 virtual containers.
                # Mapping them to the proper AWS region and anonymous access prevents handshake timeouts
                # and connection drops. We also set AWS_MAX_ATTEMPTS for object_store retries,
                # and apply a strict max_concurrent_requests limit on RepositoryConfig.
                max_attempts = kwargs.get("max_scan_attempts", 5)
                with _icechunk_retry_environment(max_attempts):
                    concurrency = kwargs.get("max_concurrent_requests", 16)
                    config = icechunk.RepositoryConfig(max_concurrent_requests=int(concurrency))

                    net_timeout = int(kwargs.get("network_timeout", 60))
                    s3_conf = icechunk.s3_store(
                        anonymous=True,
                        region="us-east-1",
                        network_stream_timeout_seconds=net_timeout,
                    )

                    prefixes = [
                        "s3://noaa-gefs-pds/",
                        "s3://noaa-gfs-bdp-pds/",
                        "s3://noaa-ufs-pds/",
                    ]

                    for prefix in prefixes:
                        container = icechunk.VirtualChunkContainer(
                            url_prefix=prefix,
                            store=s3_conf,
                        )
                        config.set_virtual_chunk_container(container)

                    # Preserve containers saved in the repo (e.g. local-file
                    # file:// containers for prepared local GRIB references);
                    # a fresh S3-only config would make those refs unreadable.
                    saved_containers = icechunk.Repository.open(storage).config.virtual_chunk_containers or {}
                    for container in saved_containers.values():
                        config.set_virtual_chunk_container(container)

                    authorize = {prefix: None for prefix in set(prefixes) | set(saved_containers)}
                    repo = icechunk.Repository.open(
                        storage,
                        config=config,
                        authorize_virtual_chunk_access=authorize,
                    )
                    session = repo.readonly_session(branch="main")
                    ds = xr.open_zarr(session.store, consolidated=False, **zarr_kwargs)
                msg = f"Loaded existing Icechunk store '{name}' from {icechunk_url}."

                ds = update_history(ds, msg)
                return _apply_subsets(ds)
            except Exception as e:
                logger.error("Failed to load existing Icechunk store '%s': %s", name, e)
                raise
        else:
            # Standard Zarr
            try:
                ds = xr.open_zarr(store_path, **zarr_kwargs)
                msg = f"Loaded existing Zarr store '{name}' from {store_path}."
                ds = update_history(ds, msg)
                return _apply_subsets(ds)
            except Exception as e:
                logger.error("Failed to load existing Zarr store '%s': %s", name, e)
                raise

    def _finalize(loaded: xr.Dataset | xr.DataArray) -> xr.Dataset | xr.DataArray:
        """Subsets + family conventions for freshly retrieved data."""
        loaded = _apply_subsets(loaded)
        if family_name:
            from mdt.families import apply_family_conventions, get_family

            loaded = apply_family_conventions(loaded, get_family(str(family_name)))
        return loaded

    if use_forecast_manifest:
        manifest_ds = _load_netcdf_forecast(name, kwargs, time_axis_policy or {})
        try:
            result = _finalize(update_history(manifest_ds, f"Loaded '{name}' using forecast_manifest '{kwargs['forecast_manifest']}'."))
        except Exception:
            manifest_ds.close()
            raise
        if result is not manifest_ds:
            result.set_close(manifest_ds.close)
        return result

    # 2. Attempt VirtualiZarr Loading if enabled
    use_virtualizarr = kwargs.get("use_virtualizarr", False) or kwargs.get("use_icechunk", False)
    if use_virtualizarr and not _reader_supports_virtualizarr(dataset_type):
        # VirtualiZarr/Icechunk ingestion is gridded-only; a tabular reader (for
        # example AERONET) rejects the options. Drop them so the dataset loads
        # directly instead of failing the workflow. A configured save: step can
        # still persist the loaded data to Zarr/Icechunk afterward.
        logger.warning(
            "Dataset '%s' (type '%s') uses a tabular/point reader that does not support "
            "VirtualiZarr/Icechunk ingestion; ignoring the zarr_store ingestion options and loading directly.",
            name,
            dataset_type,
        )
        kwargs = _strip_virtualizarr_kwargs(kwargs)
        use_virtualizarr = False
    if use_virtualizarr:
        backend = "icechunk" if kwargs.get("use_icechunk", False) else kwargs.get("virtualizarr_backend", "kerchunk_json")
        store_path = kwargs.get("store_path", f"./zarr_stores/{name}/")
        icechunk_url = kwargs.get("icechunk_url") or kwargs.get("icechunk_repo", "")

        logger.info(
            "Attempting VirtualiZarr load for '%s' (backend=%s, store=%s, icechunk_url=%s)",
            name,
            backend,
            store_path,
            icechunk_url,
        )

        try:
            # Call monetio.load with all VirtualiZarr parameters
            load_kwargs = _normalize_virtualizarr_kwargs(kwargs)
            ds = monetio.load(dataset_type, **load_kwargs)
            ds = _prefer_xarray_result(ds)
            logger.info("Successfully loaded '%s' via VirtualiZarr pathway.", name)

            # Add MDT provenance tracking
            msg = f"Loaded dataset '{name}' via VirtualiZarr (backend={backend})."
            ds = update_history(ds, msg)
            return _apply_subsets(ds)

        except TypeError as e:
            # OptionUnsupportedError subclasses TypeError but reports "does not
            # support option 'X'", so check both the generic keyword rejection and
            # an explicit VirtualiZarr refusal before falling back.
            if not (_is_unsupported_keyword_type_error(e) or _is_virtualizarr_rejection(e)):
                raise
            # Handle cases where reader doesn't support VirtualiZarr kwargs yet
            logger.warning(
                "VirtualiZarr load failed for '%s' (reader does not support the option): %s. Retrying with standard monetio.load.",
                name,
                e,
            )
            fallback_kwargs = _strip_virtualizarr_kwargs(kwargs)
            logger.info("Retrying standard monetio.load with kwargs: %s", fallback_kwargs)
            ds = monetio.load(dataset_type, **fallback_kwargs)
            ds = _prefer_xarray_result(ds)
            msg = f"Loaded dataset '{name}' (VirtualiZarr fallback used)."
            ds = update_history(ds, msg)
            return _finalize(ds)

    # 3. Standard Loading Pathway
    try:
        load_kwargs = dict(kwargs)
        while True:
            try:
                ds = monetio.load(dataset_type, **load_kwargs)
                break
            except Exception as e:
                # Reader-namespace options (as_xarray for tabular readers; URL
                # builders like product/source/domain used only to discover files)
                # leak into the storage backend when the reader does not consume
                # them -- most visibly when loading local files. Drop the single
                # rejected option and retry, bounded to options we actually sent.
                option = _unsupported_option_name(e)
                if option is None or option not in load_kwargs:
                    raise
                logger.warning(
                    "Reader '%s' rejected option '%s' for '%s'; retrying without it.",
                    dataset_type,
                    option,
                    name,
                )
                load_kwargs = {k: v for k, v in load_kwargs.items() if k != option}

        ds = _prefer_xarray_result(ds)

        # Provenance Tracking
        msg = f"Loaded dataset '{name}' using type '{dataset_type}' with params {load_kwargs}."
        ds = update_history(ds, msg)

        logger.info("Successfully loaded dataset '%s'", name)
        return _finalize(ds)

    except Exception as e:
        logger.error("Failed to load dataset '%s': %s", name, e)
        raise


def _sanitize_object_variables(data: xr.Dataset | xr.DataArray) -> xr.Dataset | xr.DataArray:
    """Make object-dtype variables serializable before Zarr/Icechunk writes.

    GRIB readers (grib2io's xarray backend) attach scalar metadata coordinates
    such as ``typeOfAerosol`` whose value is ``None`` when the key does not
    apply to the selected messages. xarray cannot infer a dtype for object
    arrays containing ``None`` and aborts the write with
    "unable to infer dtype on variable None".

    Rules:
    - Variables whose values are all ``None`` carry no information: drop them
      (they are metadata placeholders, not data).
    - String/bytes/numeric object arrays keep their data; ``None`` entries are
      replaced with a typed fill value (""/b""/NaN) so a concrete dtype can be
      inferred.
    - Anything else raises a clear error naming the offending variable.

    The input is not mutated: callers pass a shallow copy (as ``save_data``
    does), and variable data is replaced, never edited in place.
    """
    if isinstance(data, xr.Dataset):
        var_names = list(data.variables)
    else:
        var_names = list(data.coords)
        if data.dtype == object:
            var_names.append(data.name if data.name is not None else "<data>")

    for var_name in var_names:
        if isinstance(data, xr.Dataset):
            variable = data[var_name].variable
        elif var_name in data.coords:
            variable = data.coords[var_name].variable
        else:
            variable = data.variable
        if variable.dtype != object:
            continue

        values = np.asarray(variable.values)

        # grib2io wraps GRIB codes in Grib2Metadata objects that expose the
        # numeric code via __index__/.value. Unwrap any index-able metadata
        # objects to plain ints before classification (also avoids their
        # custom __eq__ performing table lookups during the None mask).
        builtin_types = (str, bytes, int, float, bool, np.integer, np.floating, np.bool_)
        unwrapped = []
        changed = False
        for value in values.flat:
            if value is None or isinstance(value, builtin_types):
                unwrapped.append(value)
            else:
                try:
                    unwrapped.append(operator.index(value))
                    changed = True
                except TypeError:
                    unwrapped.append(value)
        if changed:
            values = np.array(unwrapped, dtype=object).reshape(values.shape)
            variable.data = values

        # xarray coerces None to NaN on assignment, so treat both as missing.
        none_mask = (values == None) | (values != values)  # noqa: E711 - elementwise on object arrays
        non_none = values[~none_mask]

        if non_none.size == 0:
            if var_name == getattr(data, "name", None) and isinstance(data, xr.DataArray):
                raise ValueError(f"Cannot serialize DataArray '{var_name}': all values are None.")
            logger.warning("Dropping None-valued metadata variable '%s' before serialization.", var_name)
            data = data.drop_vars(var_name)
            continue

        if all(isinstance(v, str) for v in non_none):
            cleaned = np.where(none_mask, "", values).astype(str)
        elif all(isinstance(v, bytes) for v in non_none):
            cleaned = np.where(none_mask, b"", values).astype(bytes)
        elif all(isinstance(v, (int, float, np.integer, np.floating, bool, np.bool_)) for v in non_none):
            cleaned = np.where(none_mask, np.nan, values).astype(float)
        else:
            raise ValueError(
                f"Cannot serialize variable '{var_name}': object dtype with unsupported Python values "
                f"({sorted({type(v).__name__ for v in non_none})})."
            )
        variable.data = cleaned

    return data


def save_data(
    name: str,
    data: xr.Dataset | xr.DataArray,
    backend: str,
    url: str,
    kwargs: Dict[str, Any] | None = None,
) -> None:
    """
    Saves an xarray Dataset or DataArray to Icechunk or a local Zarr store.

    Parameters
    ----------
    name : str
        The task name/identifier.
    data : xr.Dataset or xr.DataArray
        The xarray object to save.
    backend : str
        The storage backend to use: 'icechunk' or 'zarr'.
    url : str
        The target store URL or local path.
    kwargs : dict
        Additional arguments passed to to_zarr().
    """
    logger.info("Saving dataset '%s' to %s store at '%s'", name, backend, url)

    if not isinstance(data, (xr.Dataset, xr.DataArray)):
        raise TypeError(f"Only xarray Dataset or DataArray objects can be saved, got {type(data).__name__}")

    # Materialize lazy (Dask-backed) data before writing. Reader-produced
    # graphs (e.g. grib2io decode chains wrapped in dask-expr HLG sequences)
    # are not serializable by the distributed scheduler, so computing them
    # with the default (distributed) scheduler fails with
    # "Could not serialize object of type _HLGExprSequence". Use the local
    # threaded scheduler: the write stays self-contained in this worker and
    # prepared datasets are bounded by the request.
    # Combined multi-model datasets can carry inconsistent per-variable chunk
    # shapes along shared dims; even .chunks raises on those, so unify first
    # (no-op for numpy-backed data), then materialize.
    data = data.unify_chunks()
    if any(hasattr(v.data, "dask") for v in (data.variables.values() if isinstance(data, xr.Dataset) else [data.variable])):
        # Bound the thread pool: the default ThreadPoolExecutor sizes itself to
        # the CPU count, which on a large shared login node spawns ~1000 threads
        # and can deadlock/GIL-thrash on a big materialization. A small fixed
        # pool keeps the write stable and self-contained in this worker.
        from concurrent.futures import ThreadPoolExecutor

        import dask

        n_workers = max(1, min(8, os.cpu_count() or 1))
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            with dask.config.set(pool=pool):
                data = data.compute(scheduler="threads")

    # Clear variable and coordinate encodings to prevent write failures
    # from decode-only backend codecs (such as grib2io/Grib2SerializerCodec) when writing to Zarr.
    data = data.copy(deep=False)
    if isinstance(data, xr.Dataset):
        for var in data.variables:
            data[var].encoding = {}
    else:
        for coord in data.coords:
            data[coord].encoding = {}
    data.encoding = {}

    # GRIB metadata placeholders (e.g. scalar 'typeOfAerosol' = None) are not
    # serializable; drop or type them before handing the data to to_zarr.
    data = _sanitize_object_variables(data)

    import pathlib
    import shutil

    kwargs = kwargs or {}

    if backend == "icechunk":
        import icechunk

        # Ensure parent directories exist
        pathlib.Path(url).parent.mkdir(parents=True, exist_ok=True)

        if url.startswith("s3://"):
            parts = url[5:].split("/", 1)
            bucket = parts[0]
            prefix = parts[1] if len(parts) > 1 else None
            storage = icechunk.s3_storage(bucket=bucket, prefix=prefix, region="us-east-1")
        else:
            storage = icechunk.local_filesystem_storage(url)

        # Open or create repo
        repo = icechunk.Repository.open_or_create(storage)
        session = repo.writable_session(branch="main")

        try:
            data.to_zarr(session.store, mode="w", consolidated=False, **kwargs)
            session.commit(f"MDT Saved dataset: {name}")
            logger.info("Successfully committed dataset '%s' to Icechunk at '%s'", name, url)
        except Exception as e:
            logger.error("Failed to save to Icechunk: %s", e)
            raise
    elif backend == "zarr":
        # Atomic write (feature 001-prep-fixed-allocation, research.md R4):
        # write to a sibling tmp dir, then rename over the target so an
        # interrupted save never leaves a half-written store that could be
        # mistaken for a complete cache. The previous store survives until
        # the new one is fully written.
        target = pathlib.Path(url)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = target.with_name(f"{target.name}.tmp-{os.getpid()}")
        if tmp_path.exists():
            shutil.rmtree(tmp_path)

        try:
            data.to_zarr(str(tmp_path), mode="w", **kwargs)
            if target.exists():
                shutil.rmtree(target)
            tmp_path.replace(target)
            logger.info("Successfully saved dataset '%s' to Zarr at '%s'", name, url)
        except Exception as e:
            if tmp_path.exists():
                shutil.rmtree(tmp_path, ignore_errors=True)
            logger.error("Failed to save to Zarr: %s", e)
            raise
    else:
        raise ValueError(f"Unsupported save backend '{backend}'. Supported: 'icechunk', 'zarr'.")
