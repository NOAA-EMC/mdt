import inspect
import logging
from pathlib import Path
from typing import Any, Dict, List, Union, cast

import numpy as np
import pandas as pd
import xarray as xr

from mdt.tasks.plotting import _filter_by_region, _find_region_variable, _is_empty
from mdt.utils import discover_spatial_dims, to_xarray, update_history

logger = logging.getLogger(__name__)


def compute_statistics(
    name: str,
    metrics: List[str],
    input_data: Union[xr.Dataset, xr.DataArray],
    kwargs: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Compute statistics on paired data using monet-stats with Dask support.

    Adheres to the Aero Protocol by calling metrics directly on Xarray
    objects, allowing the backend (NumPy or Dask) to handle the data
    without forcing re-chunking or memory-intensive operations.

    When a ``regions`` list is present in kwargs, computes metrics separately
    for each region by filtering the input data and substituting ``{region}``
    in the savename. Spaces in region names are replaced with underscores.

    When the input carries a model dimension, metrics are computed per model.
    Without regions, a specified ``savename`` receives one combined table with
    a column per model (labeled by the model coordinate values) instead of
    separate per-model files. With regions, per-model savename suffixes are
    kept so region placeholders remain distinct.

    Parameters
    ----------
    name : str
        The identifier for this statistics task.
    metrics : List[str]
        A list of metric names to compute (e.g., ['rmse', 'bias', 'corr']).
    input_data : xr.Dataset or xr.DataArray
        The paired dataset containing both model and observational data.
    kwargs : Dict[str, Any]
        Additional keyword arguments passed to the monet_stats metric functions.
        Common keys: `obs_var`, `mod_var`, `weights`, `dim`.
        Requested weights are required unless `allow_unweighted_fallback=True`
        explicitly permits an unsupported metric to run unweighted. Missing
        named weight variables always raise an error. Regional statistics
        with an explicit `dim` use per-region reductions to preserve the
        dimensions not being reduced.

    Returns
    -------
    Dict[str, Any]
        When regions are specified, a dictionary mapping region names to their
        per-region results dictionaries. Otherwise, a dictionary mapping metric
        names to their computed results.

    Raises
    ------
    ImportError
        If monet-stats is not installed.
    ValueError
        If regions are specified but savename does not contain ``{region}``
        placeholder, or if no region label variable is found in the dataset.

    Examples
    --------
    >>> metrics = ['rmse', 'mb']
    >>> kwargs = {'obs_var': 'obs', 'mod_var': 'mod', 'weights': 'w'}
    >>> results = compute_statistics('test_stats', metrics, ds, kwargs)
    """
    kwargs = dict(kwargs)
    input_data = to_xarray(input_data)
    # Separation of concerns: region definitions live in MONET; MDT only
    # resolves an optional `region_mask` name into a region list.
    from mdt.tasks.region_masks import resolve_region_options

    kwargs = resolve_region_options(kwargs)
    regions = kwargs.pop("regions", None)

    model_dim = kwargs.pop("model_dim", input_data.attrs.get("mdt_model_dim", "model") if isinstance(input_data, xr.Dataset) else "model")
    if isinstance(input_data, xr.Dataset) and model_dim in input_data.dims:
        results = {}
        savename = kwargs.get("savename")
        for model in input_data[model_dim].values.tolist():
            model_kwargs = dict(kwargs)
            if regions:
                # Per-region files need distinct names: keep the per-model suffix.
                if model_kwargs.get("savename"):
                    path = Path(model_kwargs["savename"])
                    model_kwargs["savename"] = str(path.with_name(f"{path.stem}_{model}{path.suffix}"))
            else:
                # All models share one output file with per-model columns.
                model_kwargs.pop("savename", None)
            model_data = input_data.sel({model_dim: model})
            results[str(model)] = compute_statistics(
                name=f"{name}_{model}", metrics=metrics, input_data=model_data, kwargs={**model_kwargs, **({"regions": regions} if regions else {})}
            )
        if savename and not regions:
            _save_combined_statistics(name, results, savename)
        return results

    # Feature 002 (FR-010, data-model.md §6): grouped statistics. Each group
    # (e.g. pressure level or band) gets its own column in one combined table,
    # with a mandatory sample-count row 'n' (SC-003).
    group_by = kwargs.pop("group_by", None)
    if group_by:
        return _compute_grouped(name, metrics, input_data, kwargs, group_by)

    if regions:
        if not isinstance(input_data, xr.Dataset):
            raise ValueError("Region filtering requires an xarray Dataset.")
        savename_template = kwargs.get("savename", "")
        if "{region}" not in savename_template:
            raise ValueError(f"Statistics '{name}': savename must contain '{{region}}' placeholder when regions are specified.")
        region_var = _find_region_variable(input_data, kwargs.get("region_mask_name"))
        # No materialization here. Paired data arrives already materialized
        # from the pairing boundary; calling .compute() inside a Dask worker
        # is a nested-compute hazard that OOM-killed the scheduler on the
        # 6-month global run (workers each duplicated the full dataset).

        # Backend choice: sum-derivable metrics (rmse/mb/mae/r2/corr/ioa_m/nse)
        # are computed for ALL regions in a couple of grouped passes (flox
        # accelerates the reduction) instead of one full pass per region and
        # metric. Metrics needing the raw distribution (fac2, wasserstein, ...)
        # still take the per-region path. `stats_backend: per_region` forces
        # the old behaviour.
        from mdt.tasks.grouped_stats import compute_grouped_metrics, supported_metrics

        backend = str(kwargs.pop("stats_backend", "auto")).lower()
        derivable, unsupported = supported_metrics(metrics)
        obs_var = kwargs.get("obs_var", "obs")
        mod_var = kwargs.get("mod_var", "mod")
        weights = kwargs.get("weights")
        weights_name = weights if isinstance(weights, str) else None
        use_grouped = (
            backend != "per_region"
            and kwargs.get("dim") is None
            and bool(derivable)
            and obs_var in input_data
            and mod_var in input_data
        )
        if backend != "per_region" and kwargs.get("dim") is not None:
            logger.info("Statistics '%s': using per-region backend to honor explicit reduction dimensions.", name)

        all_results: Dict[str, Any] = {}
        if use_grouped:
            grouped = compute_grouped_metrics(
                input_data,
                input_data[region_var],
                [*derivable, "n"],
                obs_var,
                mod_var,
                weights=weights_name,
            )
            labels = list(next(iter(grouped.values()), {}))
            logger.info(
                "Statistics '%s': grouped backend computed %d metric(s) for %d region(s) in one reduction.",
                name,
                len(derivable),
                len(labels),
            )
            for region in labels:
                region_results: dict[str, xr.Dataset | xr.DataArray] = {metric: vals[region] for metric, vals in grouped.items() if region in vals}
                if unsupported:
                    # Raw-distribution metrics for this region only.
                    filtered = _filter_by_region(input_data, region_var, region)
                    if not _is_empty(filtered):
                        raw_kwargs = {k: v for k, v in kwargs.items() if k not in {"savename"}}
                        region_results.update(_compute_single(name, unsupported, filtered, raw_kwargs))
                region_savename = savename_template.replace("{region}", str(region).replace(" ", "_"))
                _save_statistics(name, region_results, region_savename)
                all_results[str(region)] = region_results
            return all_results

        all_results = {}
        for region in regions:
            filtered = _filter_by_region(input_data, region_var, region)
            if _is_empty(filtered):
                logger.warning("Statistics '%s': region '%s' has no data, skipping.", name, region)
                continue
            region_savename = savename_template.replace("{region}", region.replace(" ", "_"))
            region_kwargs = {**kwargs, "savename": region_savename}
            region_kwargs.pop("regions", None)
            region_results = _compute_single(name, metrics, filtered, region_kwargs)
            all_results[region] = region_results
        return all_results
    else:
        return _compute_single(name, metrics, input_data, kwargs)


def _compute_single(
    name: str,
    metrics: List[str],
    input_data: Union[xr.Dataset, xr.DataArray],
    kwargs: Dict[str, Any],
) -> Dict[str, Union[xr.Dataset, xr.DataArray]]:
    """
    Compute statistics for a single dataset (no region filtering).

    Parameters
    ----------
    name : str
        The identifier for this statistics task.
    metrics : List[str]
        A list of metric names to compute.
    input_data : xr.Dataset or xr.DataArray
        The data to compute metrics on.
    kwargs : Dict[str, Any]
        Additional keyword arguments for metric functions.

    Returns
    -------
    Dict[str, Union[xr.Dataset, xr.DataArray]]
        A dictionary mapping metric names to their results.
    """
    logger.info("Computing statistics '%s' for metrics: %s", name, metrics)
    input_data = to_xarray(input_data)

    try:
        import monet_stats

        resolved_metrics = [(metric_name, _find_metric(monet_stats, metric_name)) for metric_name in metrics]
        missing = [metric_name for metric_name, metric_func in resolved_metrics if not metric_func]
        if missing:
            raise ValueError(f"Unknown monet_stats metric(s): {', '.join(missing)}")

        results = {}
        if kwargs.get("include_sample_count") and isinstance(input_data, xr.Dataset):
            obs_name = kwargs.get("obs_var", "obs")
            mod_name = kwargs.get("mod_var", "mod")
            obs, mod = input_data[obs_name], input_data[mod_name]
            valid = np.isfinite(obs) & np.isfinite(mod)
            results["n"] = valid.sum()
            input_data = input_data.assign({obs_name: obs.where(valid), mod_name: mod.where(valid)})
        for metric_name, metric_func in resolved_metrics:
            logger.debug("Processing metric: %s", metric_name)

            try:
                result = _execute_metric(input_data, metric_func, kwargs)
                result = to_xarray(result)

                # Provenance Tracking (Aero Protocol Rule 2.3)
                msg = f"Computed {metric_name} with params: {kwargs}"
                result = update_history(result, msg)

                results[metric_name] = result
            except Exception as e:
                logger.error("Failed to compute %s: %s", metric_name, e)
                raise

        logger.info("Successfully computed statistics '%s'", name)

        # Save results to file if savename is specified
        savename = kwargs.get("savename")
        if savename:
            role = input_data.attrs.get("reference_role") if isinstance(input_data, xr.Dataset) else None
            source = input_data.attrs.get("reference_source") if isinstance(input_data, xr.Dataset) else None
            _save_statistics(name, results, savename, reference_role=role, reference_source=source)

        return results

    except ImportError:
        logger.error("monet-stats is not installed. Please install it to use this task.")
        raise


_GROUP_DIM_ALIASES = {
    "level": ("level", "lev", "z", "pressure", "plev"),
    "band": ("band",),
    "region": ("region",),
}


def _compute_grouped(
    name: str,
    metrics: List[str],
    input_data: Union[xr.Dataset, xr.DataArray],
    kwargs: Dict[str, Any],
    group_by: Any,
) -> Dict[str, Any]:
    """Per-group statistics with sample counts (feature 002 FR-010/SC-003).

    ``group_by`` names a grouping key (``level``, ``band``, ``region``); the
    corresponding dimension/coordinate is resolved via known aliases. Each
    group value is computed independently (never silently aggregated across
    levels) and written as one combined table with a column per group plus a
    mandatory ``n`` row counting valid obs/model pairs.
    """
    import numpy as np

    keys = [group_by] if isinstance(group_by, str) else list(group_by)
    if len(keys) != 1:
        raise ValueError(f"Statistics '{name}': group_by supports one key in v1, got {keys}.")
    key = str(keys[0])
    if not isinstance(input_data, xr.Dataset):
        raise ValueError(f"Statistics '{name}': group_by requires an xarray Dataset.")
    candidates = _GROUP_DIM_ALIASES.get(key, (key,))
    dim = next((c for c in candidates if c in input_data.dims or c in input_data.coords), None)
    if dim is None:
        raise ValueError(f"Statistics '{name}': group_by '{key}' not found (looked for {candidates}).")
    values = np.unique(input_data[dim].values)
    obs_var = kwargs.get("obs_var", "obs")
    mod_var = kwargs.get("mod_var", "mod")
    savename = kwargs.pop("savename", None)
    results: Dict[str, Any] = {}
    for value in values:
        subset = input_data.sel({dim: value})
        label = f"{key}={value}"
        group_results = _compute_single(f"{name}_{label}", metrics, subset, dict(kwargs))
        if obs_var in subset and mod_var in subset:
            valid = subset[obs_var].notnull() & subset[mod_var].notnull()
            group_results["n"] = xr.DataArray(int(valid.sum().compute() if hasattr(valid.sum(), "compute") else valid.sum()))
        else:
            group_results["n"] = xr.DataArray(0)
        results[label] = group_results
    if savename:
        _save_combined_statistics(name, results, savename)
    return results


def _find_metric(module: Any, metric_name: str) -> Any:
    """
    Robust discovery of metric functions in monet-stats.

    Parameters
    ----------
    module : Any
        The module to search for the metric (usually monet_stats).
    metric_name : str
        The name of the metric to find (case-insensitive).

    Returns
    -------
    Any or None
        The metric function if found, else None.
    """
    # 1. Alias Handling (Aero Protocol Standard)
    aliases = {"BIAS": "mb", "MBIAS": "mb"}
    upper_name = metric_name.upper()
    if upper_name in aliases:
        target_name = aliases[upper_name]
        logger.debug(f"Alias found: mapping '{metric_name}' to '{target_name}'")
    else:
        target_name = metric_name

    # 2. Direct lookup
    if hasattr(module, target_name):
        logger.debug(f"Found metric '{target_name}' via direct lookup.")
        return getattr(module, target_name)

    # 3. Case-insensitive search
    for attr in dir(module):
        if attr.lower() == target_name.lower():
            logger.debug(f"Found metric '{target_name}' via case-insensitive search as '{attr}'.")
            return getattr(module, attr)

    # 4. Search in sub-module
    if hasattr(module, "stats"):
        for attr in dir(module.stats):
            if attr.lower() == target_name.lower():
                logger.debug(f"Found metric '{target_name}' in 'stats' submodule as '{attr}'.")
                return getattr(module.stats, attr)

    try:
        mod_name = module.__name__
    except AttributeError:
        mod_name = str(module)

    logger.warning(f"Metric '{target_name}' could not be found in {mod_name}")
    return None


def _execute_metric(
    data: Union[xr.Dataset, xr.DataArray],
    func: Any,
    kwargs: Dict[str, Any],
) -> Union[xr.Dataset, xr.DataArray]:
    """
    Execute metric from monet-stats with native Xarray/Dask support.

    This function orchestrates the execution by resolving weights and
    dimensions, and checking for native backend support via inspection.

    Parameters
    ----------
    data : xr.Dataset or xr.DataArray
        The data object to process.
    func : Any
        The metric function to execute.
    kwargs : Dict[str, Any]
        Parameters for the metric execution, including obs/mod variable names
        and weighting options.

    Returns
    -------
    xr.Dataset or xr.DataArray
        The computed metric result.

    Notes
    -----
    Aero Protocol: Preserves Dask laziness and ensures backend-agnostic behavior.
    """
    obs_var = kwargs.get("obs_var", "obs")
    mod_var = kwargs.get("mod_var", "mod")
    weights = kwargs.get("weights")
    dim = kwargs.get("dim")
    allow_unweighted_fallback = kwargs.get("allow_unweighted_fallback", False)
    if not isinstance(allow_unweighted_fallback, bool):
        raise ValueError("allow_unweighted_fallback must be a boolean.")

    # Filter out MDT-specific keys for the standard metric call
    # MDT-only keys never reach a monet-stats metric signature.
    _mdt_keys = {
        "obs_var",
        "mod_var",
        "weights",
        "dim",
        "savename",
        "allow_unweighted_fallback",
        "include_sample_count",
        "region_mask_name",
        "regions",
        "group_by",
    }
    call_kwargs = {k: v for k, v in kwargs.items() if k not in _mdt_keys}

    if isinstance(data, (xr.Dataset, xr.DataArray)):
        # 1. Extract Target Data
        if isinstance(data, xr.Dataset):
            target_obs = data[obs_var]
            target_mod = data[mod_var]
        else:
            target_obs = None  # Not used for single DataArray metrics
            target_mod = data

        # 2. Resolve Weights and Dimensions
        w = None
        if weights is not None:
            if isinstance(weights, str):
                if isinstance(data, xr.Dataset) and weights in data:
                    w = data[weights]
                elif isinstance(data, xr.DataArray) and weights in data.coords:
                    w = data.coords[weights]
                else:
                    raise ValueError(f"Requested weight variable '{weights}' was not found in the input data.")
            else:
                w = weights

        # Resolve axis/dim for monet-stats (standardizing on 'axis' for metrics)
        axis = dim
        if axis is None:
            # Try to discover spatial dims if none provided
            lat_dim, lon_dim = discover_spatial_dims(data)
            axis = [d for d in [lat_dim, lon_dim] if d is not None]
            if not axis:
                axis = None

        # Check function signature for native support
        try:
            sig = inspect.signature(func)
            has_weights = "weights" in sig.parameters
            axis_param = "axis" if "axis" in sig.parameters else ("dim" if "dim" in sig.parameters else None)
        except (ValueError, TypeError):
            # Fallback for built-ins or functions without signatures
            has_weights = False
            axis_param = None

        # 3. Weighted Logic (Aero Protocol + monet-stats backend)
        fallback_message = None
        if w is not None:
            if has_weights:
                # Direct call if metric supports weights natively
                if axis_param:
                    call_kwargs[axis_param] = axis
                if target_obs is not None:
                    return cast(Union[xr.Dataset, xr.DataArray], func(target_obs, target_mod, weights=w, **call_kwargs))
                return cast(Union[xr.Dataset, xr.DataArray], func(target_mod, weights=w, **call_kwargs))

            # MDT Architecture Rule: Rely solely on monet-stats for statistical computations.
            # Manual fallbacks have been removed to ensure scientific consistency
            # and to minimize maintenance overhead.
            metric_name = getattr(func, "__name__", "")
            if not allow_unweighted_fallback:
                raise ValueError(
                    f"Metric '{metric_name}' does not support requested weights. "
                    "Choose a weighted metric or explicitly set allow_unweighted_fallback: true."
                )
            fallback_message = (
                f"Metric '{metric_name}' computed unweighted because it does not support requested weights; allow_unweighted_fallback=True."
            )
            logger.warning(fallback_message)

        # 4. Standard Fallback (Unweighted or natively supported axis)
        if axis_param:
            call_kwargs[axis_param] = axis

        if target_obs is not None:
            result = func(target_obs, target_mod, **call_kwargs)
        else:
            result = func(target_mod, **call_kwargs)
        if fallback_message:
            result = update_history(to_xarray(result), fallback_message)
        return cast(Union[xr.Dataset, xr.DataArray], result)

    raise TypeError(f"Statistics require xarray input, got {type(data).__name__}.")


def _scalar_rows(results: Dict[str, Any]) -> Dict[str, Any]:
    """Reduce each metric result to a single scalar value for tabular output."""
    import numpy as np

    rows = {}
    for metric, value in results.items():
        if isinstance(value, xr.Dataset):
            value = value.to_array().mean(skipna=True)
        if isinstance(value, xr.DataArray):
            v = value.mean(skipna=True).compute().item()
        elif hasattr(value, "item") and getattr(value, "ndim", 0) == 0:
            v = value.item()
        elif hasattr(value, "item"):
            v = np.asarray(value).mean().item()
        elif isinstance(value, np.ndarray):
            v = value.mean().item()
        else:
            v = value
        rows[metric] = v
    return rows


def _save_combined_statistics(name: str, results: Dict[str, Dict[str, Any]], savename: str) -> None:
    """Save multi-model statistics as one table with a column per model.

    Parameters
    ----------
    name : str
        The statistics task name.
    results : dict
        Mapping of model labels to their per-metric results dictionaries.
    savename : str
        Output file path. Extension determines format (.csv, .json, else
        Markdown). Metrics are rows; each model label becomes a column.
    """
    rows = {model: _scalar_rows(model_results) for model, model_results in results.items()}
    df = pd.DataFrame(rows)
    df.index.name = "Metric"

    if savename.endswith(".csv"):
        df.to_csv(savename)
        logger.info("Saved combined statistics to %s (CSV, %d models)", savename, len(rows))
    elif savename.endswith(".json"):
        df.to_json(savename, indent=2)
        logger.info("Saved combined statistics to %s (JSON, %d models)", savename, len(rows))
    else:
        md = f"# Statistics: {name}\n\n"
        models = list(rows)
        md += "| Metric | " + " | ".join(models) + " |\n"
        md += "|--------|" + "|".join(["-------"] * len(models)) + "|\n"
        for metric in df.index:
            cells = " | ".join(f"{df.loc[metric, model]:.4f}" for model in models)
            md += f"| {metric} | {cells} |\n"
        with Path(savename).open("w") as f:
            f.write(md)
        logger.info("Saved combined statistics to %s (Markdown, %d models)", savename, len(rows))


def _save_statistics(
    name: str,
    results: Dict[str, Any],
    savename: str,
    reference_role: str | None = None,
    reference_source: str | None = None,
) -> None:
    """Save computed statistics to a file (CSV or Markdown).

    Parameters
    ----------
    name : str
        The statistics task name.
    results : dict
        Mapping of metric names to computed values.
    savename : str
        Output file path. Extension determines format:
        - .csv → CSV file
        - .md → Markdown table
        - .json → JSON file
        - anything else → Markdown table
    reference_role, reference_source : str, optional
        FR-024: when the reference is a substitute (e.g. MERRA-2 radiation
        standing in for CERES), every table states it — never presented as
        the requested observations.
    """
    rows = _scalar_rows(results)

    df = pd.DataFrame([rows], index=[name])
    substitute_note = None
    if reference_role == "substitute":
        substitute_note = f"substitute reference: {reference_source or 'reanalysis'} (not the requested observations)"

    if savename.endswith(".csv"):
        df.to_csv(savename)
        logger.info("Saved statistics to %s (CSV)", savename)
    elif savename.endswith(".json"):
        payload = df.to_dict()
        if reference_role:
            payload["reference_role"] = reference_role
            payload["reference_source"] = reference_source
        import json

        Path(savename).write_text(json.dumps(payload, indent=2, default=str))
        logger.info("Saved statistics to %s (JSON)", savename)
    else:
        # Default: Markdown table
        md = f"# Statistics: {name}\n\n"
        if substitute_note:
            md += f"> **Reference**: {substitute_note}\n\n"
        md += "| Metric | Value |\n|--------|-------|\n"
        for metric, value in rows.items():
            md += f"| {metric} | {value:.4f} |\n"
        with Path(savename).open("w") as f:
            f.write(md)
        logger.info("Saved statistics to %s (Markdown)", savename)
