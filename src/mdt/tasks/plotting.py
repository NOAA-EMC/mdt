import logging
import re
import threading
from pathlib import Path
from typing import Any, Dict, Optional, Union, cast

import numpy as np
import pandas as pd
import xarray as xr

from mdt.utils import to_xarray

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Region filtering helpers
# ---------------------------------------------------------------------------


def _sanitize_region_name(region: str) -> str:
    """Replace characters that are not alphanumeric, hyphens, or periods with underscores."""
    return re.sub(r"[^a-zA-Z0-9\-.]", "_", region)


def _find_region_variable(data: xr.Dataset, preferred: str | None = None) -> str:
    """Find the region label variable in the dataset (added by query_mask).

    ``preferred`` names the mask variable (``region_mask_name`` from the task
    config) and wins outright: other string variables can sit on the same grid
    (GHCNh ships a ``mesh`` character field), and guessing between them would
    silently group by the wrong column. Without a hint, 0-dimensional string
    variables are skipped because they are a stored mask *name* rather than
    labels; the largest remaining label array wins.
    """
    if not isinstance(data, xr.Dataset):
        raise ValueError("Region filtering requires an xarray Dataset.")
    if preferred and preferred in data.data_vars:
        return str(preferred)
    candidates = [str(var) for var in data.data_vars if (data[var].dtype == object or data[var].dtype.kind in ("U", "S")) and data[var].ndim > 0]
    if not candidates:
        raise ValueError("No region label variable found in dataset. Ensure a mask is applied during pairing.")
    return max(candidates, key=lambda name: data[name].size)


def _filter_by_region(data: xr.Dataset, region_var: str, region_name: str) -> xr.Dataset:
    """Filter dataset to only points matching the given region."""
    mask = data[region_var] == region_name
    # Xarray needs a concrete indexer for drop=True. Materialize only the
    # region labels, keeping the scientific variables lazy after artifact reload.
    if mask.chunks is not None:
        mask = mask.compute()
    return data.where(mask, drop=True)


def _is_empty(data: Union[xr.Dataset, xr.DataArray]) -> bool:
    """Check if filtered dataset has no data points."""
    if isinstance(data, xr.Dataset):
        for var in data.data_vars:
            if data[var].size == 0:
                return True
            return False
    return len(data) == 0


def _format_time_range(data: Union[xr.Dataset, xr.DataArray, Dict[str, Any]]) -> str | None:
    """Extract and format a time range from common dataset types."""
    times = None

    if isinstance(data, (xr.Dataset, xr.DataArray)):
        if "time" in data.coords:
            times = pd.to_datetime(data["time"].values, errors="coerce")
        elif "time" in data.dims:
            times = pd.to_datetime(data["time"].values, errors="coerce")
    if times is None:
        return None

    valid_times = pd.Series(times).dropna()
    if valid_times.empty:
        return None

    t0 = valid_times.min()
    t1 = valid_times.max()

    fmt = "%Y-%m-%d"
    if t0 == t1:
        return str(t0.strftime(fmt))
    return f"{t0.strftime(fmt)} to {t1.strftime(fmt)}"


def _get_var_pair(plot_kwargs: Dict[str, Any]) -> tuple[Any, Any]:
    """Resolve observation/model variable names from common plotting kwargs.

    Values may be a single variable name or a list/tuple of model columns
    (overlay plots), so the return type is intentionally wide.
    """
    col1 = plot_kwargs.get("col1") or plot_kwargs.get("var1")
    col2 = plot_kwargs.get("col2") or plot_kwargs.get("var2")
    if col1 is None and plot_kwargs.get("y") is not None:
        col1 = str(plot_kwargs.get("y"))
    return col1, col2


# Plot types whose monet-plots classes accept a list of model variables and
# render every model on one shared axis (overlay comparison).
_OVERLAY_PLOT_TYPES = frozenset({"scatter", "timeseriesstat", "timeseriesstats", "taylor"})
# Single-map plot types: overlaying several models on one map is inappropriate,
# so multi-model inputs are rendered as a facet grid (one panel per model).
_FACET_PLOT_TYPES = frozenset({"spatial_bias_scatter", "spatial", "spatial_contour"})


def _pivot_model_columns(data: xr.Dataset, model_dim: str, kwargs: Dict[str, Any]) -> tuple[xr.Dataset, Dict[str, Any]] | None:
    """Turn a model-indexed dataset into per-model columns for overlay plots.

    The observation variable is shared across models (taken from the first
    model); the model variable becomes one column per model, named after the
    model so legends read cleanly. Returns ``None`` when the plot kwargs do not
    declare a single observation/model variable pair, leaving the caller to
    fall back to per-model plots.
    """
    obs_key = next((k for k in ("var1", "col1", "x") if kwargs.get(k)), None)
    mod_key = next((k for k in ("var2", "col2", "y") if kwargs.get(k)), None)
    if obs_key is None or mod_key is None:
        return None
    obs_var, mod_var = kwargs[obs_key], kwargs[mod_key]
    if not isinstance(obs_var, str) or not isinstance(mod_var, str):
        return None
    if obs_var not in data.variables or mod_var not in data.variables:
        return None

    models = data[model_dim].values.tolist()
    pivoted = data.sel({model_dim: models[0]})[[obs_var]]
    columns: list[str] = []
    for model in models:
        label = str(model)
        if label == obs_var or label in pivoted.variables:
            label = f"{mod_var}_{_sanitize_region_name(label)}"
        pivoted[label] = data.sel({model_dim: model})[mod_var]
        columns.append(label)
    pivoted.attrs = dict(data.attrs)

    overlay_kwargs = dict(kwargs)
    overlay_kwargs[mod_key] = columns
    return pivoted, overlay_kwargs


def _generate_facet_plot(
    name: str,
    plot_type: str,
    input_data: xr.Dataset,
    model_dim: str,
    kwargs: Dict[str, Any],
) -> Any:
    """Render one panel per model in a single facet-gridded figure.

    Used for map-style plots where overlaying models on one axis would be
    misleading. Each panel is drawn by the same per-model plot class on a
    shared figure; panels keep identical color limits when ``vmin``/``vmax``
    are configured so they remain visually comparable.
    """
    import math

    import matplotlib

    matplotlib.use("agg")
    import matplotlib.pyplot as plt

    kwargs = dict(kwargs)
    savename = kwargs.pop("savename", f"{name}.png")
    title = kwargs.pop("title", None)
    col_wrap = max(1, int(kwargs.pop("col_wrap", 2)))
    figsize = kwargs.pop("figsize", None)

    models = input_data[model_dim].values.tolist()
    ncols = min(col_wrap, len(models))
    nrows = math.ceil(len(models) / ncols)
    if figsize is None:
        figsize = (6.0 * ncols, 5.0 * nrows)

    fig = plt.figure(figsize=figsize)
    subplot_kw: Dict[str, Any] = {}
    if plot_type.lower() in _FACET_PLOT_TYPES:
        import cartopy.crs as ccrs

        subplot_kw["projection"] = ccrs.PlateCarree()

    for index, model in enumerate(models):
        ax = fig.add_subplot(nrows, ncols, index + 1, **subplot_kw)
        panel_kwargs = dict(kwargs)
        # Panels share the figure: suppress per-panel save/close and titles.
        panel_kwargs.update(fig=fig, ax=ax, savename=None, auto_title=False)
        _generate_static_plot(f"{name}_{model}", plot_type, input_data.sel({model_dim: model}), panel_kwargs)
        ax.set_title(str(model))

    fig.suptitle(title or name.replace("_", " ").title())
    fig.tight_layout()
    fig.savefig(savename)
    plt.close(fig)
    logger.info("Saved Track A facet plot '%s' (%d models) to %s", name, len(models), savename)
    return fig


def _promote_constructor_kwargs(
    plot_type: str, constructor_kwargs: Dict[str, Any], plot_kwargs: Dict[str, Any]
) -> tuple[Dict[str, Any], Dict[str, Any]]:
    """Move plot-type-specific options from plot() kwargs into constructor kwargs."""
    if plot_type.lower() in _FACET_PLOT_TYPES and "resolution" in plot_kwargs:
        constructor_kwargs["resolution"] = plot_kwargs.pop("resolution")

    if plot_type.lower() == "spatial_bias_scatter":
        if "cbar_label" in plot_kwargs and "cbar_label" not in constructor_kwargs:
            constructor_kwargs["cbar_label"] = plot_kwargs.pop("cbar_label")
        elif "colorbar_label" in plot_kwargs and "cbar_label" not in constructor_kwargs:
            constructor_kwargs["cbar_label"] = plot_kwargs.pop("colorbar_label")

    if plot_type.lower() == "spatial":
        for key in ("vmin", "vmax", "cmap"):
            if key in constructor_kwargs and key not in plot_kwargs:
                plot_kwargs[key] = constructor_kwargs.pop(key)
    return constructor_kwargs, plot_kwargs


def _extract_pair_values(
    data: Union[xr.Dataset, xr.DataArray, Dict[str, Any]], col1: str, col2: str
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Extract paired finite arrays for global metric calculation."""
    a = None
    b = None

    if isinstance(data, xr.Dataset) and col1 in data and col2 in data:
        a = np.asarray(data[col1].values).ravel()
        b = np.asarray(data[col2].values).ravel()
    if a is None or b is None:
        return None, None

    mask = np.isfinite(a) & np.isfinite(b)
    if not np.any(mask):
        return None, None
    return a[mask], b[mask]


def _compute_xarray_global_stat(data: xr.Dataset, col1: str, col2: str, stat_name: str) -> float | None:
    """Reduce paired xarray variables lazily and materialize only the scalar result."""
    if col1 not in data or col2 not in data:
        return None
    a, b = data[col1], data[col2]
    valid = np.isfinite(a) & np.isfinite(b)
    a, b = a.where(valid), b.where(valid)
    diff = b - a
    stat = stat_name.lower()
    if stat == "rmse":
        result = (diff**2).mean(skipna=True) ** 0.5
    elif stat in ("mb", "bias", "mean_bias"):
        result = diff.mean(skipna=True)
    elif stat == "mae":
        result = abs(diff).mean(skipna=True)
    elif stat in ("r", "corr", "correlation"):
        result = xr.corr(a, b)
    else:
        return None
    value = result.compute().item()
    return float(value) if np.isfinite(value) else None


def _compute_global_stat(a: np.ndarray, b: np.ndarray, stat_name: str) -> float | None:
    """Compute a scalar global comparison metric."""
    if a.size == 0 or b.size == 0:
        return None

    s = stat_name.lower()
    diff = b - a

    if s == "rmse":
        return float(np.sqrt(np.mean(diff**2)))
    if s in ("mb", "bias", "mean_bias"):
        return float(np.mean(diff))
    if s == "mae":
        return float(np.mean(np.abs(diff)))
    if s in ("r", "corr", "correlation"):
        if a.size < 2:
            return None
        return float(np.corrcoef(a, b)[0, 1])

    return None


def _build_plot_title(
    name: str,
    plot_type: str,
    data: Union[xr.Dataset, xr.DataArray, Dict[str, Any]],
    plot_kwargs: Dict[str, Any],
    title_main: str | None,
    requested_global_stat: str | None,
) -> str:
    """Build a consistent title: main | time range | global stat."""
    col1, col2 = _get_var_pair(plot_kwargs)

    main = title_main
    if not main:
        if col1 and col2:
            col2_text = ", ".join(str(c) for c in col2) if isinstance(col2, (list, tuple)) else str(col2)
            main = f"{col2_text} vs {col1}"
        else:
            main = name.replace("_", " ").title()

    time_range = _format_time_range(data)

    # A single global statistic is only meaningful for one observation/model
    # pair; overlay plots with several model columns skip it.
    if isinstance(col2, (list, tuple)):
        col2 = None
    stat_name = requested_global_stat or plot_kwargs.get("stat")
    if not stat_name and col1 and col2:
        if "rmse" in plot_type.lower():
            stat_name = "rmse"
        elif "bias" in plot_type.lower():
            stat_name = "mb"
        else:
            stat_name = None

    stat_text = None
    if stat_name and col1 and col2:
        if isinstance(data, xr.Dataset):
            value = _compute_xarray_global_stat(data, str(col1), str(col2), str(stat_name))
        else:
            a, b = _extract_pair_values(data, str(col1), str(col2))
            value = _compute_global_stat(a, b, str(stat_name)) if a is not None and b is not None else None
        if value is not None and np.isfinite(value):
            stat_text = f"{str(stat_name).upper()}={value:.3f}"

    pieces = [main]
    if time_range:
        pieces.append(time_range)
    if stat_text:
        pieces.append(stat_text)

    return " | ".join(pieces)


def generate_plot(
    name: str,
    plot_type: str,
    input_data: Union[xr.Dataset, xr.DataArray, Dict[str, Any]],
    kwargs: Dict[str, Any],
    track: str = "A",
    named_inputs: Optional[Dict[str, Any]] = None,
) -> Any:
    """
    Generate visualizations using the Two-Track Rule.

    Track A (Publication): matplotlib + cartopy.
    Track B (Exploration): hvplot / geoviews.

    Aggregate verification figures (scorecard, ridgeline, radar, performance,
    statsmap) are delegated to :mod:`mdt.tasks.verification_plots`, which builds
    the long-format tables and calls the monet-plots renderer. They group *by*
    region, so the per-region loop below must not apply to them.

    When a ``regions`` list is present in kwargs, produces one plot per region
    by filtering the input data and substituting ``{region}`` in the savename.

    Parameters
    ----------
    name : str
        The identifier for this plotting task.
    plot_type : str
        The type of plot to generate (e.g., 'spatial', 'scatter', 'timeseries').
    input_data : xarray.Dataset, xarray.DataArray, or dict of xarray objects
        The data to plot.
    kwargs : dict
        Additional keyword arguments to pass to the plotting function.
    track : str, optional
        Visualization track: 'A' for Static, 'B' for Interactive. Default is 'A'.

    Returns
    -------
    object or list
        The plot object (Matplotlib figure or HoloViews object), or a list of
        plot objects when regions are specified.

    Examples
    --------
    >>> fig = generate_plot("my_plot", "spatial", ds, {"savename": "spatial.png"}, track="A")
    """

    def normalize(value: Any) -> Any:
        if isinstance(value, dict):
            return {key: normalize(item) for key, item in value.items()}
        # xarray objects need no conversion (to_xarray would return them unchanged),
        # so only pandas containers are routed through it.
        if isinstance(value, (pd.DataFrame, pd.Series)):
            return to_xarray(value)
        return value

    input_data = normalize(input_data)
    # Aggregate verification figures own their own grouping and consume either
    # paired data or statistics results, so they must run before the model-pivot
    # and per-region logic below.
    from mdt.tasks.verification_plots import VERIFICATION_PLOT_TYPES, generate_verification_plot

    if plot_type.lower() in VERIFICATION_PLOT_TYPES:
        return generate_verification_plot(name, plot_type, input_data, kwargs, named_inputs=named_inputs)

    model_dim = kwargs.pop("model_dim", input_data.attrs.get("mdt_model_dim", "model") if isinstance(input_data, xr.Dataset) else "model")
    if isinstance(input_data, xr.Dataset) and model_dim in input_data.dims:
        if track == "A" and plot_type.lower() in _OVERLAY_PLOT_TYPES:
            # Scatter/Taylor/timeseries-stat classes plot a list of model
            # variables on one axis: compare all models in a single figure.
            pivoted = _pivot_model_columns(input_data, model_dim, kwargs)
            if pivoted is not None:
                pivot_data, pivot_kwargs = pivoted
                return _generate_single_plot(name, plot_type, pivot_data, pivot_kwargs, track)
        if track == "A" and plot_type.lower() in _FACET_PLOT_TYPES:
            # Maps cannot overlay models meaningfully: one panel per model.
            return _generate_facet_plot(name, plot_type, input_data, model_dim, kwargs)
        results = {}
        for model in input_data[model_dim].values.tolist():
            model_kwargs = dict(kwargs)
            if model_kwargs.get("savename"):
                path = Path(model_kwargs["savename"])
                model_kwargs["savename"] = str(path.with_name(f"{path.stem}_{_sanitize_region_name(str(model))}{path.suffix}"))
            results[str(model)] = generate_plot(
                name=f"{name}_{model}", plot_type=plot_type, input_data=input_data.sel({model_dim: model}), kwargs=model_kwargs, track=track
            )
        return results
    # Separation of concerns: region definitions live in MONET. Resolve FIRST so
    # an explicit `regions` list is seen (popping it early would look like
    # "regions omitted" and expand to every region in the mask).
    from mdt.tasks.region_masks import resolve_region_options

    kwargs = resolve_region_options(kwargs)
    regions = kwargs.pop("regions", None)
    # Provenance-only key: must never reach a plot constructor.
    region_mask_name = kwargs.pop("region_mask_name", None)

    if regions:
        if not isinstance(input_data, xr.Dataset):
            raise ValueError("Region filtering requires an xarray Dataset.")
        savename_template = kwargs.get("savename", f"{name}.png")
        if "{region}" not in savename_template:
            raise ValueError(f"Plot '{name}': savename must contain '{{region}}' placeholder when regions are specified.")
        region_var = _find_region_variable(input_data, region_mask_name)
        # No materialization here: paired data is materialized once at the
        # pairing boundary. Nested .compute() inside a Dask worker duplicates
        # the dataset per worker and has taken the scheduler down.
        region_results = []
        for region in regions:
            filtered = _filter_by_region(input_data, region_var, region)
            if _is_empty(filtered):
                logger.warning("Plot '%s': region '%s' has no data, skipping.", name, region)
                continue
            region_savename = savename_template.replace("{region}", _sanitize_region_name(region))
            region_kwargs = {**kwargs, "savename": region_savename}
            result = _generate_single_plot(name, plot_type, filtered, region_kwargs, track)
            region_results.append(result)
        return region_results
    else:
        return _generate_single_plot(name, plot_type, input_data, kwargs, track)


def _generate_single_plot(
    name: str,
    plot_type: str,
    input_data: Union[xr.Dataset, xr.DataArray, Dict[str, Any]],
    kwargs: Dict[str, Any],
    track: str = "A",
) -> Any:
    """Generate a single plot (dispatches to static or interactive track)."""
    logger.info("Generating plot '%s' [Track %s] of type: %s", name, track, plot_type)

    if isinstance(input_data, dict):
        typed_values = [v for v in input_data.values() if isinstance(v, (xr.Dataset, xr.DataArray))]
        if len(typed_values) == 1:
            input_data = typed_values[0]

    if track == "A":
        return _generate_static_plot(name, plot_type, input_data, kwargs)
    elif track == "B":
        return _generate_interactive_plot(name, plot_type, input_data, kwargs)
    else:
        raise ValueError(f"Unknown track '{track}'. Use 'A' (Static) or 'B' (Interactive).")


_PLOT_MODULES_LOCK = threading.Lock()
# Mutable state holder: a module-level bool would be narrowed to the literal
# False by mypy, which then reports the in-lock guard as unreachable.
_PLOT_MODULE_STATE: Dict[str, bool] = {"loaded": False}


def _load_plot_modules() -> None:
    """Import monet_plots plot modules once per process.

    The lock covers the import itself: plot tasks run concurrently on worker
    threads, and two simultaneous first imports of the same module raise
    ``_DeadlockError`` from the import machinery, which also leaves the module
    unregistered so later class lookups fail (observed on the global
    verification run).
    """
    # Single check *inside* the lock rather than a double-checked fast path:
    # the unlocked variant relies on another thread mutating the flag, which
    # static analysers (correctly, for a single-threaded view) call unreachable.
    # Acquiring this lock is negligible next to rendering a figure.
    with _PLOT_MODULES_LOCK:
        if _PLOT_MODULE_STATE["loaded"]:
            return
        import importlib
        import pkgutil

        try:
            # Import the package itself inside the lock: plot modules are also
            # reached from verification_plots and from monet_plots' own
            # __init__, so an unguarded first import in another thread is what
            # triggers the deadlock.
            import monet_plots  # noqa: F401
            import monet_plots.plots as m_plots

            for _, module_name, _ in pkgutil.iter_modules(m_plots.__path__):
                try:
                    importlib.import_module(f"monet_plots.plots.{module_name}")
                except Exception:
                    logger.debug("Could not import monet_plots plot module %s", module_name, exc_info=True)
        except Exception:
            logger.warning("Could not dynamically import monet_plots submodules", exc_info=True)
        finally:
            _PLOT_MODULE_STATE["loaded"] = True


def _find_plot_class(plot_type: str) -> Any:
    """
    Dynamically discover any plot class in monet_plots based on plot_type.

    Supports both case-insensitive, dash/underscore flexible matches, and
    automatically walks all monet_plots.plots submodules to register new plot
    classes on-the-fly.

    Parameters
    ----------
    plot_type : str
        The name of the plot type (e.g., 'spatial', 'scatter', 'timeseries').

    Returns
    -------
    Any
        The plot class from monet_plots.

    Raises
    ------
    ValueError
        If no matching plot class is found.
    """
    import sys

    # Load (and therefore import monet_plots) before touching the package here:
    # the load is serialized, so this thread never races another one.
    _load_plot_modules()
    import monet_plots

    # 2. Search for the class inside all loaded monet_plots.plots submodules
    # Standardize types and attributes to be alphanumeric-only for maximum naming flexibility
    cleaned_type = plot_type.lower().replace("plot", "").replace("_", "").replace("-", "")

    # Priority mapping for common types to exact classes
    priority_map = {
        "spatial": "SpatialImshowPlot",
        "spatial_grid": "SpatialFacetGridPlot",
        "facet_grid": "FacetGridPlot",
        # The class name does not contain the plot type as a prefix match the
        # generic scan can rely on, so name it explicitly.
        "taylor": "TaylorDiagramPlot",
        "temporal_scorecard": "TemporalScorecardPlot",
    }
    priority_target = priority_map.get(plot_type.lower())

    # Priority classes must be resolved BEFORE the generic name match: several
    # spatial modules expose a keyword-only ``SpatialPlot`` base class whose
    # cleaned name equals "spatial", so exact matching would hand back a base
    # class that cannot accept data.
    if priority_target:
        for mod_name, module in list(sys.modules.items()):
            if mod_name.startswith("monet_plots.plots.") and hasattr(module, priority_target):
                cls = getattr(module, priority_target)
                if callable(cls):
                    logger.debug("Discovered priority plot class '%s' in module '%s' for type '%s'", priority_target, mod_name, plot_type)
                    return cls

    for mod_name, module in list(sys.modules.items()):
        if mod_name.startswith("monet_plots.plots."):
            for attr in dir(module):
                # Filter to only plotting classes or specific named wrappers
                if attr.endswith("Plot") or attr in ("Meteogram", "UpperAir", "VerticalSlice", "Windrose"):
                    cleaned_attr = attr.lower().replace("plot", "").replace("_", "").replace("-", "")
                    if cleaned_attr == cleaned_type or attr.lower() == plot_type.lower():
                        cls = getattr(module, attr)
                        if callable(cls):
                            logger.debug("Discovered plot class '%s' in module '%s' for type '%s'", attr, mod_name, plot_type)
                            return cls

    # Fallback to substring match across loaded modules if no exact match was found
    for mod_name, module in list(sys.modules.items()):
        if mod_name.startswith("monet_plots.plots."):
            for attr in dir(module):
                if attr.endswith("Plot") or attr in ("Meteogram", "UpperAir", "VerticalSlice", "Windrose"):
                    cleaned_attr = attr.lower().replace("plot", "").replace("_", "").replace("-", "")
                    if cleaned_type in cleaned_attr:
                        cls = getattr(module, attr)
                        if callable(cls):
                            logger.debug("Discovered plot class '%s' in module '%s' via substring match for type '%s'", attr, mod_name, plot_type)
                            return cls

    # Fallback: Search top-level monet_plots module attributes
    for attr in dir(monet_plots):
        if attr.lower() == plot_type.lower() or attr.lower() == f"{plot_type.lower()}plot":
            cls = getattr(monet_plots, attr)
            if callable(cls):
                logger.debug("Discovered fallback plot class '%s' at top-level for type '%s'", attr, plot_type)
                return cls

    raise ValueError(f"Could not find a plot class in monet_plots for type: '{plot_type}'")


def _generate_static_plot(
    name: str,
    plot_type: str,
    input_data: Union[xr.Dataset, xr.DataArray, Dict[str, Any]],
    kwargs: Dict[str, Any],
) -> Any:
    """Track A: Static plotting with monet-plots (Matplotlib + Cartopy)."""
    import matplotlib

    matplotlib.use("agg")  # Non-interactive backend for thread safety

    savename = kwargs.pop("savename", f"{name}.png")
    title_main = kwargs.pop("title", None)
    requested_global_stat = kwargs.pop("global_stat", None)
    auto_title = kwargs.pop("auto_title", True)
    spatial_mean = kwargs.pop("spatial_mean", False) or kwargs.pop("spatial_average", False)

    try:
        plot_class = _find_plot_class(plot_type)
        if not callable(plot_class):
            raise ValueError(f"Discovered plot type '{plot_type}' is not a valid callable class.")

        data = input_data

        # Handle multi-column overlay: 'columns' plots multiple lines on one axis
        # Supports both list format: ["t2m", "TMP_2maboveground"]
        # and dict format: {col_name: {label: "...", color: "..."}, ...}
        columns_raw = kwargs.pop("columns", None)
        # Also support single 'column' for backward compatibility
        if columns_raw is None and "column" in kwargs:
            columns_raw = [kwargs.pop("column")]

        # Normalize to list of (col_name, label, color) tuples
        columns_spec = []
        if isinstance(columns_raw, dict):
            for col_name, opts in columns_raw.items():
                if isinstance(opts, dict):
                    columns_spec.append((col_name, opts.get("label", col_name), opts.get("color", None)))
                else:
                    columns_spec.append((col_name, col_name, None))
        elif isinstance(columns_raw, list):
            for col in columns_raw:
                columns_spec.append((col, col, None))

        if columns_spec and len(columns_spec) > 1:
            if plot_type == "profile":
                import xarray as xr

                var2_val = kwargs.get("var2", "press")
                first_col, first_label, first_color = columns_spec[0]

                # The multi-column profile path operates on Dataset-like data.
                plot_data = cast(xr.Dataset, data)
                # Preserve 1D vertical sounding coordinates and variables before taking temporal mean over valid_time
                preserved_vars = {}
                for c in ("press", "temp"):
                    if c in plot_data:
                        val = plot_data[c]
                        if "valid_time" in val.dims:
                            preserved_vars[c] = val.isel(valid_time=0, drop=True)
                        else:
                            preserved_vars[c] = val

                if "valid_time" in plot_data.dims:
                    plot_data = plot_data.mean(dim="valid_time", skipna=True)

                # Re-assign preserved variables and coordinates
                for c, val in preserved_vars.items():
                    if c in plot_data.coords:
                        plot_data = plot_data.assign_coords({c: val})
                    else:
                        plot_data[c] = val

                # 1. Find the target/observation pressure coordinate
                target_press_name = None
                for name in ("press", "pressure"):
                    if name in plot_data:
                        target_press_name = name
                        break

                # 2. Find and interpolate the GFS model vertical dimension
                if target_press_name is not None:
                    target_press = plot_data[target_press_name]
                    for col in list(plot_data.variables.keys()):
                        if col in ("temperature", "TMP_2maboveground", "TMP"):
                            # Find matching vertical dimension name
                            vertical_dim = None
                            for dim in ("isobaric_surface", "isobaric", "isobaricInhPa", "plev", "lev", "level", "pressure"):
                                if dim in plot_data[col].dims:
                                    vertical_dim = dim
                                    break

                            if vertical_dim is not None:
                                try:
                                    gfs_vals = plot_data[vertical_dim].values
                                    igra_vals = target_press.values

                                    # Align Pa vs hPa unit differences
                                    aligned_target_press = target_press
                                    if gfs_vals.max() < 2000 and igra_vals.max() > 10000:
                                        aligned_target_press = aligned_target_press / 100.0
                                        logger.info("Scaled IGRA pressure levels from Pa to hPa for GFS alignment.")
                                    elif gfs_vals.max() > 10000 and igra_vals.max() < 2000:
                                        aligned_target_press = aligned_target_press * 100.0
                                        logger.info("Scaled IGRA pressure levels from hPa to Pa for GFS alignment.")

                                    # Perform the 1D interpolation
                                    plot_data[col] = plot_data[col].interp({vertical_dim: aligned_target_press})
                                    logger.info(
                                        "Successfully interpolated GFS profile along '%s' to IGRA '%s' levels.",
                                        vertical_dim,
                                        target_press_name,
                                    )
                                except Exception as e:
                                    logger.warning("Failed to vertically interpolate GFS profile to IGRA: %s", e)

                plot_obj = plot_class(data=plot_data, var1=plot_data[first_col], var2=plot_data[var2_val], label=first_label)
                if hasattr(plot_obj, "plot"):
                    plot_obj.plot(color=first_color if first_color else "black")

                for col, label, color in columns_spec[1:]:
                    if col in plot_data:
                        # Defense-in-depth: Ensure shapes align before plotting to prevent crashes
                        if plot_data[col].shape != plot_data[var2_val].shape:
                            logger.warning(
                                "Skipping overlay plot for column '%s' because its shape %s does not match vertical coordinate '%s' shape %s.",
                                col,
                                plot_data[col].shape,
                                var2_val,
                                plot_data[var2_val].shape,
                            )
                            continue
                        plot_obj.ax.plot(plot_data[col], plot_data[var2_val], label=label, color=color if color else "red")

                plot_obj.ax.set_ylabel(var2_val)

                # Meteorological standard: Plot pressure coordinate on log scale and invert Y-axis (height decreases as pressure decreases)
                if "press" in var2_val.lower() or "isobaric" in var2_val.lower():
                    try:
                        plot_obj.ax.set_yscale("log")
                        plot_obj.ax.invert_yaxis()
                        import matplotlib.ticker as ticker

                        plot_obj.ax.yaxis.set_major_formatter(ticker.ScalarFormatter())
                        plot_obj.ax.yaxis.set_minor_formatter(ticker.NullFormatter())
                        logger.info("Configured logarithmic and reversed vertical pressure coordinate on profile plot Y-axis.")
                    except Exception as e:
                        logger.warning("Could not set log scale or invert y-axis: %s", e)

                plot_obj.ax.legend()
                plot_obj.fig.tight_layout()
                plot_obj.save(savename)
                logger.info("Saved Track A profile plot '%s' (%d lines) to %s", name, len(columns_spec), savename)

                if hasattr(plot_obj, "close"):
                    plot_obj.close()
                return plot_obj

            # Multi-line overlay: create one plot with first variable, then overlay others
            constructor_keys = {"x", "plotargs", "fillargs", "title", "ylabel", "label"}
            constructor_kwargs = {k: v for k, v in kwargs.items() if k in constructor_keys}
            plot_kwargs = {k: v for k, v in kwargs.items() if k not in constructor_keys}

            # Create the plot with the first column
            first_col, first_label, first_color = columns_spec[0]
            # Only pass plotargs to plot classes that support it (TimeSeriesPlot)
            init_kwargs = {"y": first_col, "label": first_label}
            if first_color and hasattr(plot_class, "_plot_xarray"):
                # TimeSeriesPlot uses plotargs for line styling
                init_kwargs["plotargs"] = {"color": first_color}
            plot_obj = plot_class(data, **init_kwargs, **constructor_kwargs)
            if hasattr(plot_obj, "plot"):
                plot_obj.plot(**plot_kwargs)

            # Overlay additional columns directly on the same axes
            import xarray as xr

            for col, label, color in columns_spec[1:]:
                if isinstance(data, xr.Dataset) and col in data:
                    var_data = data[col]
                    # Reduce to time dimension (mean over spatial dims)
                    x_dim = constructor_kwargs.get("x", "time")
                    dims_to_reduce = [d for d in var_data.dims if d != x_dim]
                    if dims_to_reduce:
                        mean_data = var_data.mean(dim=dims_to_reduce)
                    else:
                        mean_data = var_data

                    plot_kw = {"label": label}
                    if color:
                        plot_kw["color"] = color

                    # If variable has no time dimension (e.g., single forecast time),
                    # broadcast as a constant line across the time axis
                    if x_dim not in mean_data.dims:
                        if x_dim in data.dims:
                            const_val = float(mean_data.values)
                            plot_obj.ax.axhline(y=const_val, linestyle="--", **plot_kw)
                        else:
                            continue
                    else:
                        # Drop NaN so matplotlib connects valid points
                        mean_data = mean_data.dropna(x_dim)
                        if len(mean_data) > 0:
                            mean_data.plot.line(ax=plot_obj.ax, label=label, color=color)

            plot_obj.ax.legend()
            plot_obj.fig.tight_layout()
            plot_obj.save(savename)
            logger.info("Saved Track A plot '%s' (%d lines) to %s", name, len(columns_spec), savename)

            if hasattr(plot_obj, "close"):
                plot_obj.close()

            return plot_obj

        # Single column (or no column specified)
        if columns_spec and len(columns_spec) == 1:
            kwargs["y"] = columns_spec[0][0]
            if columns_spec[0][1] != columns_spec[0][0]:
                kwargs["label"] = columns_spec[0][1]
        elif "y" not in kwargs:
            kwargs.pop("column", None)  # Remove if still present

        # Separate kwargs into constructor args and plot() args.
        # Include params for all supported plot classes:
        # TimeSeriesPlot: x, y, plotargs, fillargs, title, ylabel, label
        # TaylorDiagramPlot: col1, col2, label1, scale
        # ScatterPlot: x, y, c, colorbar, title
        # SpatialBiasScatterPlot: col1, col2, vmin, vmax, ncolors, fact, cmap
        constructor_keys = {
            "x",
            "y",
            "plotargs",
            "fillargs",
            "title",
            "style",
            "ylabel",
            "label",
            "col1",
            "col2",
            "label1",
            "scale",
            "c",
            "colorbar",
            "vmin",
            "vmax",
            "ncolors",
            "fact",
            "cmap",
            "obs_col",
            "mod_cols",
            "mod_col",
            "metrics",
            "metrics_data",
            "bias_col",
            "error_col",
            "label_col",
            "metric",
            "goal",
            "criteria",
            "modelvar",
            "obsvar",
            "gridobj",
            "discrete",
            "col",
            "row",
            "col_wrap",
            "size",
            "aspect",
            "var1",
            "var2",
            "normalize",
            "show_error_table",
            "comparison_groups",
            "time_col",
            "second_dim",
            "fig",
            "ax",
            # Spatial coordinate disambiguation when paired data carries both
            # lat/lon and latitude/longitude aliases (monet-plots geo.identify_coords).
            "lon_coord",
            "lat_coord",
        }
        constructor_kwargs = {k: v for k, v in kwargs.items() if k in constructor_keys}
        plot_kwargs = {k: v for k, v in kwargs.items() if k not in constructor_keys}
        constructor_kwargs, plot_kwargs = _promote_constructor_kwargs(plot_type, constructor_kwargs, plot_kwargs)

        # For spatial plots, reduce time dimension to mean (one value per station)
        import xarray as xr

        if isinstance(data, xr.Dataset) and "time" in data.dims and len(data.dims) > 1 and plot_type in ("spatial_bias_scatter", "spatial"):
            data = data.mean(dim="time", skipna=True)

        # For timeseries plots of point datasets (where 'time' is the flat station-indexing dimension),
        # optionally group by 'time' and take the mean to compute the spatial average timeseries across all sites.
        if isinstance(data, xr.Dataset) and "time" in data.dims and len(data.dims) == 1 and plot_type == "timeseries" and spatial_mean:
            data = data.groupby("time").mean(skipna=True)
            logger.info("Computed spatial average timeseries across all sites for '%s'.", name)

        # SpatialImshow expects monotonic 1D map axes. Some regridded outputs
        # carry both 1D (lat/lon) and 2D (latitude/longitude) coordinates;
        # prefer the 1D axes for imshow-style rendering.
        if (
            plot_type == "spatial"
            and isinstance(data, xr.DataArray)
            and "lat" in data.coords
            and "lon" in data.coords
            and "latitude" in data.coords
            and "longitude" in data.coords
            and data.coords["latitude"].ndim == 2
            and data.coords["longitude"].ndim == 2
            and data.coords["lat"].ndim == 1
            and data.coords["lon"].ndim == 1
        ):
            data = data.drop_vars(["latitude", "longitude"])

        if plot_type == "spatial" and isinstance(data, xr.DataArray) and data.ndim > 2:
            data = data.squeeze(drop=True)

        # If modelvar is specified, subset the dataset to only that variable
        if isinstance(data, xr.Dataset) and "modelvar" in constructor_kwargs:
            modelvar = constructor_kwargs["modelvar"]
            if modelvar in data:
                data = data[[modelvar]]

        # Scatter: align obs/model NaN patterns so the plot backend's per-array
        # NaN drop yields equal-length x/y. Radiation/humidity pairs often have
        # different gaps (QC flags, nighttime, missing leads); without a joint
        # mask the backend raises "x and y must be the same size".
        if plot_type == "scatter" and isinstance(data, xr.Dataset):
            c1, c2 = _get_var_pair({**constructor_kwargs, **plot_kwargs})
            if isinstance(c1, str) and isinstance(c2, str) and c1 in data and c2 in data:
                joint = np.isfinite(data[c1]) & np.isfinite(data[c2])
                data = data.assign({c1: data[c1].where(joint), c2: data[c2].where(joint)})

        states = plot_kwargs.pop("states", False) if plot_type.lower() in _FACET_PLOT_TYPES else False
        plot_obj = plot_class(data, **constructor_kwargs)

        if hasattr(plot_obj, "plot"):
            plot_obj.plot(**plot_kwargs)

        if states:
            import cartopy.feature as cfeature

            # Polygon outlines include coastal edges; use internal boundary lines instead.
            state_lines = cfeature.NaturalEarthFeature(
                category="cultural",
                name="admin_1_states_provinces_lines",
                scale=plot_obj.resolution,
            )
            state_style = {"facecolor": "none", "edgecolor": "black", "linewidth": 0.5}
            if isinstance(states, dict):
                state_style.update(states)
            plot_obj.ax.add_feature(state_lines, **state_style)

        if auto_title and hasattr(plot_obj, "ax") and plot_obj.ax is not None:
            merged_plot_kwargs = {**constructor_kwargs, **plot_kwargs}
            built_title = _build_plot_title(
                name,
                plot_type,
                data,
                merged_plot_kwargs,
                title_main,
                requested_global_stat,
            )
            plot_obj.ax.set_title(built_title)

        # savename=None marks a facet panel drawn on a shared figure: the
        # facet caller saves and closes the figure once all panels are drawn.
        if savename is not None:
            plot_obj.save(savename)
            logger.info("Saved Track A plot '%s' to %s via monet-plots", name, savename)

            if hasattr(plot_obj, "close"):
                plot_obj.close()

        return plot_obj

    except ValueError as e:
        raise NotImplementedError(f"Static plot type '{plot_type}' not supported: {e}") from e


def _generate_interactive_plot(
    name: str,
    plot_type: str,
    input_data: Union[xr.Dataset, xr.DataArray, Dict[str, Any]],
    kwargs: Dict[str, Any],
) -> Any:
    """Track B: Interactive plotting with monet-plots (HvPlot/GeoViews)."""
    # Pop savename if it exists, though Track B usually doesn't save to file immediately
    kwargs.pop("savename", None)

    try:
        plot_class = _find_plot_class(plot_type)
        if not callable(plot_class):
            raise ValueError(f"Discovered plot type '{plot_type}' is not a valid callable class.")

        # MDT Architecture Rule: Data remains in its native format (Xarray) during orchestration.
        # Plot classes in monet-plots are responsible for any internal data conversions.
        data = input_data

        plot_obj = plot_class(data, **kwargs)

        if not hasattr(plot_obj, "hvplot"):
            raise AttributeError(f"Plot class '{plot_class.__name__}' does not support interactive hvplot.")

        logger.info("Generated Track B interactive plot '%s' via monet-plots", name)
        return plot_obj.hvplot(**kwargs)

    except (ValueError, AttributeError) as e:
        raise NotImplementedError(f"Interactive plot type '{plot_type}' not supported: {e}") from e
