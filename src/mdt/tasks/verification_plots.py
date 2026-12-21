"""Aggregate verification figures built on paired data and statistics results.

MDT owns the *tables* these figures consume (long-format records with explicit
region, variable, metric and threshold labels); MONET's ``monet_plots`` classes
own the rendering. Nothing in this module re-implements a plotting primitive or
a metric definition that already lives upstream.

Figure families
---------------
``scorecard``
    Region x variable grid of a chosen metric, coloured by that metric. Input is
    one or more *statistics* tasks, so the cells are the numbers the run already
    reported (no second reduction pass).
``ridgeline``
    Distribution of the model-minus-observation error per region (joyplot).
    Input is paired data, so no aggregation is needed at all.
``radar``
    Normalized skill metrics per region on a polar axis
    (``monet_plots.verification_metrics.compute_radar_metrics``).
``performance``
    Roebber performance diagram (POD vs success ratio) for thresholded events,
    with the contingency table counted here and the isolines drawn upstream.
``statsmap``
    Map of a *field* statistic, e.g. the per-grid-cell RMSE left after
    ``statistics: kwargs: dim: [time]``. Input is a statistics task.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

#: Plot types routed to this module instead of the generic monet-plots dispatch.
VERIFICATION_PLOT_TYPES = frozenset({"scorecard", "ridgeline", "radar", "performance", "statsmap"})

#: Default metric for a scorecard when the config does not name one.
DEFAULT_SCORECARD_METRIC = "rmse"

#: Default normalized skill set for a radar chart.
DEFAULT_RADAR_METRICS = ("R", "NMB", "NME", "RMSE", "MAE", "d1", "E1")


def _savename(kwargs: Mapping[str, Any], name: str, default_suffix: str = ".png") -> str:
    """Return the configured savename, creating its directory."""
    savename = kwargs.get("savename") or f"{name}{default_suffix}"
    directory = Path(str(savename)).parent
    if str(directory) not in ("", "."):
        directory.mkdir(parents=True, exist_ok=True)
    return str(savename)


def _region_variable(data: Any) -> str | None:
    """Return the region label variable name carried by paired data, if any."""
    from mdt.tasks.plotting import _find_region_variable

    try:
        return _find_region_variable(data)
    except Exception:
        return None


def _as_float(value: Any) -> float | None:
    """Coerce a (possibly xarray-wrapped, possibly lazy) statistic to a float."""
    if value is None:
        return None
    try:
        array = np.asarray(getattr(value, "values", value))
        if array.size != 1:
            return None
        scalar = float(array.ravel()[0])
    except (TypeError, ValueError):
        return None
    return scalar if np.isfinite(scalar) else None


def paired_frame(
    data: Any,
    obs: str,
    mod: str,
    region_var: str | None = None,
    *,
    max_points: int | None = None,
    seed: int = 0,
    model_dim: str | None = None,
) -> pd.DataFrame:
    """Flatten paired data into a tidy frame with an ``error`` column.

    Numeric arrays are pulled once with ``.values`` — paired data arrives
    materialized from the pairing boundary, so this is an in-memory copy of the
    columns the figure needs, never a re-execution of the graph.

    Parameters
    ----------
    data
        Paired ``xarray.Dataset`` (or ``DataArray`` when ``obs``/``mod`` are
        ignored and the array itself is the single value column).
    obs, mod
        Variable names held by ``data``.
    region_var
        Optional region label variable; added as a ``region`` column.
    max_points
        Uniform random subsample size for figures whose cost is linear in point
        count (radar, performance). ``None`` keeps every pair.
    seed
        Seed for the subsample, so a rerun draws the same points.
    """
    import xarray as xr

    if isinstance(data, xr.DataArray):
        frame = pd.DataFrame({"obs": np.asarray(data.values).ravel()})
        frame["mod"] = frame["obs"]
        return frame

    if not isinstance(data, xr.Dataset):
        frame = pd.DataFrame(data)
        if {"obs", "mod"} <= set(frame.columns):
            frame["error"] = frame["mod"] - frame["obs"]
        return frame

    missing = [name for name in (obs, mod) if name not in data]
    if missing:
        raise ValueError(f"Paired data is missing variable(s) {missing}; available: {sorted(map(str, data.data_vars))}")

    # Broadcast both sides onto a common grid first. With multi-model pairing
    # the model variable carries a model dimension that the observation does
    # not, so raveling each side independently produced different lengths
    # (the classic "All arrays must be of the same length" pandas error).
    obs_da, mod_da = xr.broadcast(data[obs], data[mod])
    columns: Dict[str, np.ndarray] = {
        "obs": np.asarray(obs_da.values, dtype=float).ravel(),
        "mod": np.asarray(mod_da.values, dtype=float).ravel(),
    }
    if region_var and region_var in data:
        # Broadcast the label onto the value grid: a label carried on a subset
        # of dimensions (or a scalar mask name) must not desynchronise the
        # columns. A truly incompatible label raises here instead of producing
        # a length-mismatched frame downstream.
        label, _ = xr.broadcast(data[region_var], mod_da)
        columns["region"] = np.asarray(label.transpose(*mod_da.dims).values).ravel()
    elif region_var:
        logger.warning("Region variable '%s' is not present in the paired data; grouping is unavailable.", region_var)

    # Multi-model pairing stacks models on a dedicated dimension. Broadcast it
    # too, so every model's rows line up with the same observation grid.
    model_dim = model_dim or data.attrs.get("mdt_model_dim", "model")
    if isinstance(model_dim, str) and model_dim in data.dims:
        labels, _ = xr.broadcast(data[model_dim], mod_da)
        columns["model"] = np.asarray(labels.transpose(*mod_da.dims).values).ravel()

    frame = pd.DataFrame(columns)
    frame["error"] = frame["mod"] - frame["obs"]

    return _sample_frame(frame, max_points, seed)


def _sample_frame(frame: pd.DataFrame, max_points: int | None, seed: int = 0) -> pd.DataFrame:
    """Sample a frame while retaining observations from each model."""
    if max_points is not None and len(frame) > max_points:
        if "model" in frame:
            # Sample within each model so no model is starved of points. An
            # explicit concat keeps the grouping column and avoids the
            # groupby.apply behaviour of dropping it.
            per_model = max(1, int(max_points) // max(1, frame["model"].nunique()))
            parts = [group.sample(n=min(per_model, len(group)), random_state=seed) for _, group in frame.groupby("model", sort=False)]
            frame = pd.concat(parts, ignore_index=True)
        else:
            frame = frame.sample(n=int(max_points), random_state=seed).reset_index(drop=True)
        logger.info("Subsampled verification frame to %d of %d pairs.", len(frame), max_points)
    return frame


def build_statistics_table(
    named_results: Mapping[str, Any],
    labels: Mapping[str, str] | None = None,
    *,
    default_label: str = "model",
    models: Iterable[str] | None = None,
) -> pd.DataFrame:
    """Flatten one or more statistics-task results into ``region/variable/metric/value`` rows.

    A statistics task returns one of three nesting shapes:

    * ``{metric: value}`` -- single model, no regions;
    * ``{region: {metric: value}}`` -- single model, regions configured;
    * ``{model: {region: {metric: value}}}`` -- multi-model pairing.

    ``{model: {metric: value}}`` (multi-model, no regions) is shape-identical to
    the per-region form, so pass ``models`` to say which keys are models.
    Without it, two-level results are read as regions, which is the behaviour
    every single-model configuration relies on.
    """
    labels = labels or {}
    model_set = {str(name) for name in models} if models else None
    records: List[Dict[str, Any]] = []

    def _emit(variable: str, region: str, metric: Any, value: Any) -> None:
        scalar = _as_float(value)
        if scalar is not None:
            records.append({"region": region, "variable": variable, "metric": str(metric).lower(), "value": scalar})

    for task_name, results in named_results.items():
        if not isinstance(results, Mapping):
            logger.debug("Skipping non-mapping statistics output for '%s'.", task_name)
            continue
        variable = labels.get(task_name, default_label if len(named_results) == 1 else str(task_name))
        for outer_key, outer_value in results.items():
            if not isinstance(outer_value, Mapping):
                # Plain {metric: value} shape.
                _emit(variable, "global", outer_key, outer_value)
                continue
            if any(_as_float(value) is not None for value in outer_value.values()):
                # Two levels: either {region: {metric}} or {model: {metric}}.
                is_model = model_set is not None and str(outer_key) in model_set
                label = f"{variable} [{outer_key}]" if is_model else variable
                region = "global" if is_model else str(outer_key)
                for metric, value in outer_value.items():
                    _emit(label, region, metric, value)
                continue
            # Three levels: {model: {region: {metric: value}}}.
            for region, region_results in outer_value.items():
                if not isinstance(region_results, Mapping):
                    continue
                for metric, value in region_results.items():
                    _emit(f"{variable} [{outer_key}]", str(region), metric, value)
    return pd.DataFrame.from_records(records, columns=["region", "variable", "metric", "value"])


def contingency_table(
    frame: pd.DataFrame,
    thresholds: Iterable[float],
    *,
    label: str = "variable",
) -> pd.DataFrame:
    """Count hits/misses/false alarms/correct negatives for each threshold.

    The event is "observed at or above the threshold"; the forecast is "model at
    or above the threshold". Rows carry a ``level`` column so the performance
    diagram can group one point per threshold.
    """
    values = list(thresholds)
    if not values:
        raise ValueError("Performance diagrams need at least one threshold.")
    rows = []
    obs = frame["obs"].to_numpy()
    mod = frame["mod"].to_numpy()
    paired = np.isfinite(obs) & np.isfinite(mod)
    obs = obs[paired]
    mod = mod[paired]
    for threshold in values:
        observed = obs >= float(threshold)
        forecast = mod >= float(threshold)
        rows.append(
            {
                label: f">= {float(threshold):g}",
                "threshold": float(threshold),
                "hits": int(np.count_nonzero(observed & forecast)),
                "misses": int(np.count_nonzero(observed & ~forecast)),
                "false_alarms": int(np.count_nonzero(~observed & forecast)),
                "correct_negatives": int(np.count_nonzero(~observed & ~forecast)),
            }
        )
    return pd.DataFrame.from_records(rows)


def _resolve_regions(data: Any, kwargs: Dict[str, Any]) -> tuple[List[str] | None, str | None]:
    """Resolve an optional ``regions`` request into a concrete list of labels."""
    from mdt.tasks.region_masks import resolve_region_options

    resolved = resolve_region_options(dict(kwargs))
    regions = resolved.pop("regions", None)
    resolved.pop("region_mask_name", None)
    region_var = _region_variable(data)
    if regions is None or region_var is None:
        return None, region_var
    if isinstance(regions, str):
        return None, region_var
    return list(regions), region_var


def _auto_figsize(rows: int, cols: int = 1, *, row_inches: float = 0.22, col_inches: float = 1.7) -> tuple[float, float]:
    """Size a figure so per-group labels stay legible.

    Region-wide figures carry up to 58 groups; a default 6x4 inch canvas makes
    every tick label overlap. Height/width grow with the group counts.
    """
    height = max(4.0, 2.2 + row_inches * max(rows, 1))
    width = max(6.0, 3.0 + col_inches * max(cols, 1))
    return (width, height)


def _drop_empty_groups(frame: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    """Drop groups whose value column is entirely missing.

    Empty groups would otherwise render as blank rows/cells and their labels
    still consume space.
    """
    for column in columns:
        if column in frame:
            frame = frame[frame[column].notna()]
    return frame


def _filter_frame(frame: pd.DataFrame, region: str) -> pd.DataFrame:
    """Subset a tidy frame to one region label."""
    subset = frame[frame["region"].astype(str) == str(region)]
    return subset.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Figure builders
# ---------------------------------------------------------------------------


def plot_ridgeline(name: str, data: Any, kwargs: Dict[str, Any]) -> Any:
    """Ridgeline (joyplot) of the error distribution for every region."""
    from monet_plots.plots.ridgeline import RidgelinePlot

    kwargs = dict(kwargs)
    obs = kwargs.pop("obs_var", "obs")
    mod = kwargs.pop("mod_var", "mod")
    group_dim = kwargs.pop("group_dim", "region")
    value = kwargs.pop("value", "error")
    savename = _savename(kwargs, name)

    region_var = kwargs.pop("region_var", None) or _region_variable(data)
    frame = paired_frame(data, obs, mod, region_var or group_dim)
    column = "error" if value in ("error", "diff", "bias") else value
    if column not in frame and column in ("obs", "mod"):
        column = column
    elif column not in frame:
        raise ValueError(f"Ridgeline '{name}': unknown value '{value}'; expected 'error', 'obs' or 'mod'.")

    # Multi-model pairing: one ridge per (group, model) so both models appear in
    # the same figure, instead of the model dimension being silently dropped.
    if "model" in frame and group_dim in frame:
        frame = frame.assign(group=frame[group_dim].astype(str) + " [" + frame["model"].astype(str) + "]")
        group_dim = "group"
    elif "model" in frame and group_dim == "model":
        pass  # already grouped by model

    # One ridge per group: legibility needs height proportional to the count.
    n_groups = int(frame[group_dim].nunique()) if group_dim in frame else 1
    kwargs.setdefault("figsize", _auto_figsize(n_groups, row_inches=0.16))

    plot = RidgelinePlot(
        frame,
        group_dim=group_dim,
        x=column,
        x_range=tuple(kwargs.pop("x_range")) if kwargs.get("x_range") else None,
        scale_factor=kwargs.pop("scale_factor", 1.0),
        overlap=kwargs.pop("overlap", 0.5),
        cmap=kwargs.pop("cmap", "viridis"),
        title=kwargs.pop("title", None) or f"{name}: {column} distribution by {group_dim}",
        bw_method=kwargs.pop("bw_method", None),
        alpha=kwargs.pop("alpha", 0.8),
        quantiles=kwargs.pop("quantiles", None),
        **{k: v for k, v in kwargs.items() if k in ("figsize", "style", "dpi")},
    )
    plot.plot(gradient=kwargs.pop("gradient", True), color_by_group=kwargs.pop("color_by_group", False))
    plot.save(savename)
    plot.close()
    logger.info("Saved ridgeline '%s' to %s", name, savename)
    return savename


def plot_radar(name: str, data: Any, kwargs: Dict[str, Any]) -> Any:
    """Radar (spider) chart of normalized skill metrics, one chart per region."""
    from monet_plots.plots.radar import RadarPlot

    kwargs = dict(kwargs)
    obs = kwargs.pop("obs_var", "obs")
    mod = kwargs.pop("mod_var", "mod")
    metrics = list(kwargs.pop("metrics", DEFAULT_RADAR_METRICS))
    max_points = kwargs.pop("max_points", 20_000)
    savename_template = _savename(kwargs, name)
    regions, region_var = _resolve_regions(data, kwargs)
    frame = paired_frame(data, obs, mod, region_var)

    targets: List[tuple[str | None, pd.DataFrame]] = []
    if regions and "region" in frame:
        for region in regions:
            subset = _filter_frame(frame, region)
            if subset.empty:
                logger.warning("Radar '%s': region '%s' has no data, skipping.", name, region)
                continue
            targets.append((region, subset))
    else:
        targets.append((None, frame))

    saved: List[str] = []
    for label_region, subset in targets:
        valid = np.isfinite(subset["obs"]) & np.isfinite(subset["mod"])
        if "model" in subset:
            for model_name, model_valid in valid.groupby(subset["model"]):
                if not model_valid.any():
                    logger.warning("Radar '%s': model '%s' in region '%s' has no valid paired data, skipping.", name, model_name, label_region)
        subset = subset.loc[valid]
        if subset.empty:
            logger.warning("Radar '%s': region '%s' has no valid paired data, skipping.", name, label_region)
            continue
        subset = _sample_frame(subset, max_points)
        if "model" in subset and subset["model"].nunique() > 1:
            # One polar chart with every model as its own series: monet-plots
            # normalizes each model's metrics through compute_radar_metrics.
            import xarray as xr
            from monet_plots.verification_metrics import compute_radar_metrics

            series = []
            for model_name, model_frame in subset.groupby("model"):
                series.append(compute_radar_metrics(model_frame["obs"], model_frame["mod"], metrics=metrics).assign_coords(model=str(model_name)))
            metrics_data = xr.concat(series, dim="model")
            plot = RadarPlot(
                metrics_data=metrics_data,
                metrics=metrics,
                **{k: v for k, v in kwargs.items() if k in ("figsize", "style", "dpi")},
            )
        else:
            plot = RadarPlot(
                data=subset,
                obs_col="obs",
                mod_cols="mod",
                metrics=metrics,
                **{k: v for k, v in kwargs.items() if k in ("figsize", "style", "dpi")},
            )
        plot.plot()
        heading = kwargs.get("title") or name
        if getattr(plot, "ax", None) is not None:
            plot.ax.set_title(f"{heading}{f' - {label_region}' if label_region else ''}")
        target = savename_template.replace("{region}", str(label_region).replace(" ", "_")) if label_region else savename_template
        Path(target).parent.mkdir(parents=True, exist_ok=True)
        plot.save(target)
        plot.close()
        saved.append(target)
        logger.info("Saved radar '%s' to %s", name, target)
    if not saved:
        raise ValueError(f"Radar '{name}': no valid observation/model pairs available for the requested regions.")
    return saved


def plot_performance(name: str, data: Any, kwargs: Dict[str, Any]) -> Any:
    """Roebber performance diagram for thresholded events, one panel per region."""
    from monet_plots.plots.performance_diagram import PerformanceDiagramPlot

    kwargs = dict(kwargs)
    obs = kwargs.pop("obs_var", "obs")
    mod = kwargs.pop("mod_var", "mod")
    thresholds = kwargs.pop("thresholds", kwargs.pop("threshold", None))
    if thresholds is None:
        raise ValueError(f"Performance diagram '{name}' requires 'thresholds' (event definition).")
    if np.isscalar(thresholds):
        thresholds = [thresholds]
    label = kwargs.pop("label", "level")
    max_points = kwargs.pop("max_points", 200_000)
    savename_template = _savename(kwargs, name)
    regions, region_var = _resolve_regions(data, kwargs)
    frame = paired_frame(data, obs, mod, region_var, max_points=max_points)

    targets: List[tuple[str | None, pd.DataFrame]] = []
    if regions and "region" in frame:
        for region in regions:
            subset = _filter_frame(frame, region)
            if subset.empty:
                logger.warning("Performance diagram '%s': region '%s' has no data, skipping.", name, region)
                continue
            targets.append((region, subset))
    else:
        targets.append((None, frame))

    saved: List[str] = []
    for label_region, subset in targets:
        if "model" in subset and subset["model"].nunique() > 1:
            # One point per (model, threshold); legend distinguishes models.
            table = pd.concat(
                [
                    contingency_table(model_frame, thresholds, label=label).assign(model=str(model_name))
                    for model_name, model_frame in subset.groupby("model")
                ],
                ignore_index=True,
            )
            plot = PerformanceDiagramPlot(**{k: v for k, v in kwargs.items() if k in ("figsize", "style", "dpi")})
            plot.plot(
                table,
                counts_cols=["hits", "misses", "false_alarms", "correct_negatives"],
                label_col="model",
                title=kwargs.get("title") or f"{name}{f' - {label_region}' if label_region else ''}",
            )
        else:
            table = contingency_table(subset, thresholds, label=label)
            plot = PerformanceDiagramPlot(**{k: v for k, v in kwargs.items() if k in ("figsize", "style", "dpi")})
            plot.plot(
                table,
                counts_cols=["hits", "misses", "false_alarms", "correct_negatives"],
                label_col=label,
                title=kwargs.get("title") or f"{name}{f' - {label_region}' if label_region else ''}",
            )
        target = savename_template.replace("{region}", str(label_region).replace(" ", "_")) if label_region else savename_template
        Path(target).parent.mkdir(parents=True, exist_ok=True)
        plot.save(target)
        plot.close()
        saved.append(target)
        logger.info("Saved performance diagram '%s' to %s", name, target)
    return saved


def plot_scorecard(name: str, named_results: Mapping[str, Any], kwargs: Dict[str, Any]) -> Any:
    """Scorecard of one metric across region x variable from statistics results."""
    from monet_plots.plots.scorecard import ScorecardPlot

    kwargs = dict(kwargs)
    metric = str(kwargs.pop("value", kwargs.pop("metric", DEFAULT_SCORECARD_METRIC))).lower()
    x_col = kwargs.pop("x", None)
    y_col = kwargs.pop("y", "region")
    labels = kwargs.pop("labels", None)
    models = kwargs.pop("models", None)
    normalize = str(kwargs.pop("normalize", "auto")).lower()
    savename = _savename(kwargs, name)

    table = build_statistics_table(named_results, labels, models=models)
    if table.empty:
        raise ValueError(f"Scorecard '{name}': no statistics values were available to plot.")
    if x_col is None:
        # One statistics task carries a single variable label, so a
        # variable-by-region grid would be one column wide. Default to
        # region x metric there and to variable x region when comparing tasks.
        x_col = "variable" if table["variable"].nunique() > 1 else "metric"
    subset = table[table["metric"] == metric]
    if subset.empty:
        raise ValueError(f"Scorecard '{name}': metric '{metric}' not present; available: {sorted(table['metric'].unique())}")
    if x_col == "metric" and y_col == "region":
        # A region x metric grid colours every cell by metric, so the metric
        # filter would leave one column. Keep every metric but exactly one
        # variable: pivoting (region, metric) with several variables would
        # collide on the index.
        variables = list(table["variable"].unique())
        subset = table[table["variable"] == variables[0]]
        if len(variables) > 1:
            logger.info(
                "Scorecard '%s': region x metric grid uses variable '%s' (of %d); pass `labels` or one statistics input to choose.",
                name,
                variables[0],
                len(variables),
            )

    subset = _drop_empty_groups(subset, ["value"])
    if subset.empty:
        raise ValueError(f"Scorecard '{name}': every cell for metric '{metric}' is missing.")
    subset = _drop_empty_groups(subset, [x_col, y_col])

    # Mixed units (kelvin, pascal, m/s) cannot share one colour scale: 20,000 Pa
    # would flatten 3 K to a single shade. Scaling each column to [0, 1] keeps
    # the colour meaningful per variable while the annotation still shows the
    # real value.
    if normalize == "auto":
        normalize = "column" if x_col == "variable" and subset["variable"].nunique() > 1 else "none"
    annot_cols = kwargs.pop("annot_cols", None)
    center = kwargs.get("center")
    if normalize == "column":
        subset = subset.copy()
        subset["raw"] = subset["value"]
        # transform() keeps the grouping column (groupby().apply() drops it in
        # pandas 2.x) and scales each column independently.
        low = subset.groupby(x_col)["value"].transform("min")
        high = subset.groupby(x_col)["value"].transform("max")
        span = (high - low).where(high > low)
        subset["value"] = ((subset["value"] - low) / span).fillna(0.5)
        annot_cols = annot_cols or ["raw"]
        if center is None:
            center = 0.5
        logger.info("Scorecard '%s': colour scaled per %s to keep mixed units comparable.", name, x_col)

    kwargs.setdefault("figsize", _auto_figsize(int(subset[y_col].nunique()), int(subset[x_col].nunique())))

    plot = ScorecardPlot(**{k: v for k, v in kwargs.items() if k in ("figsize", "style", "dpi")})
    plot.plot(
        subset,
        x_col=x_col,
        y_col=y_col,
        val_col="value",
        annot_cols=annot_cols,
        cmap=kwargs.get("cmap", "RdBu_r"),
        center=0.0 if center is None else center,
        title=kwargs.get("title") or f"{name}: {metric.upper()} by {y_col} and {x_col}",
        units=kwargs.get("units"),
        lower_is_better=kwargs.get("lower_is_better"),
    )
    plot.save(savename)
    plot.close()
    logger.info("Saved scorecard '%s' to %s", name, savename)
    return savename


def plot_statsmap(name: str, results: Any, kwargs: Dict[str, Any]) -> Any:
    """Map a *field* statistic (e.g. per-cell RMSE) produced by a statistics task.

    Region-filtered statistics return a field per region, so a ``{region}``
    placeholder in ``savename`` yields one map per region; otherwise the first
    matching field is mapped once.
    """
    import xarray as xr

    from mdt.tasks.plotting import _generate_static_plot

    kwargs = dict(kwargs)
    metric = str(kwargs.pop("value", kwargs.pop("metric", DEFAULT_SCORECARD_METRIC))).lower()

    def _find(obj: Any) -> Any:
        if isinstance(obj, Mapping):
            for key, value in obj.items():
                if str(key).lower() == metric:
                    return value
            return None
        return obj

    field = _find(results)
    savename = kwargs.get("savename") or f"{name}.png"

    # Region-nested output: {region: {metric: field}}.
    if field is None and isinstance(results, Mapping):
        per_region = {str(region): _find(values) for region, values in results.items() if isinstance(values, Mapping)}
        per_region = {region: value for region, value in per_region.items() if value is not None}
        if per_region and "{region}" in str(savename):
            saved: List[str] = []
            for region, value in per_region.items():
                region_kwargs = {**kwargs, "savename": str(savename).replace("{region}", region.replace(" ", "_"))}
                saved.append(_generate_static_plot(f"{name}_{region}", "spatial", value, region_kwargs))
            return saved
        if per_region:
            field = next(iter(per_region.values()))

    if field is None:
        raise ValueError(f"Statistics map '{name}': metric '{metric}' not found in the statistics output.")
    if not isinstance(field, xr.DataArray):
        raise ValueError(f"Statistics map '{name}': metric '{metric}' is not a field (no spatial dimensions).")

    kwargs.setdefault("title", f"{name}: {metric.upper()}")
    return _generate_static_plot(name, "spatial", field, kwargs)


#: Dispatch table for the figure families this module owns.
_BUILDERS = {
    "ridgeline": plot_ridgeline,
    "radar": plot_radar,
    "performance": plot_performance,
    "scorecard": plot_scorecard,
    "statsmap": plot_statsmap,
}


def generate_verification_plot(
    name: str,
    plot_type: str,
    input_data: Any,
    kwargs: Dict[str, Any] | None = None,
    *,
    named_inputs: Mapping[str, Any] | None = None,
) -> Any:
    """Route an aggregate verification figure to its builder.

    Parameters
    ----------
    name
        Task name used for default filenames and titles.
    plot_type
        One of :data:`VERIFICATION_PLOT_TYPES`.
    input_data
        Paired data (ridgeline, radar, performance) or statistics results
        (scorecard, statsmap).
    kwargs
        Task kwargs; ``savename`` supports a ``{region}`` placeholder.
    named_inputs
        For multi-input scorecards: ``{task_name: results}``. When absent and
        ``input_data`` is a mapping of results, ``input_data`` is used directly.
    """
    key = str(plot_type).lower().replace("_", "").replace("-", "")
    builder = None
    for candidate, function in _BUILDERS.items():
        if candidate == key:
            builder = function
            break
    if builder is None:
        raise ValueError(f"Unknown verification plot type '{plot_type}'; expected one of {sorted(VERIFICATION_PLOT_TYPES)}.")

    # Import monet_plots once, serialized: worker threads must never trigger a
    # concurrent first import (that raises _DeadlockError and leaves modules
    # unregistered).
    from mdt.tasks.plotting import _load_plot_modules

    _load_plot_modules()

    kwargs = dict(kwargs or {})
    if named_inputs:
        return builder(name, named_inputs, kwargs)
    return builder(name, input_data, kwargs)
