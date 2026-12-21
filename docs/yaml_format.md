# MDT YAML Configuration Format

MDT uses a structured YAML format to define verification workflows. Each section of the configuration defines a set of tasks that MDT will execute in order of their dependencies.

## Top-Level Sections

| Section | Description |
| :--- | :--- |
| `data` | Defines model and observation datasets to load. |
| `pairing` | Specifies how datasets are matched in time and space. |
| `combine` | Merges multiple paired datasets for comparison. |
| `statistics` | Lists the verification metrics to compute. |
| `plots` | Configures visualizations. |
| `execution` | Sets up the compute environment (e.g., local or HPC). |

---

## 1. `data` Section

The `data` section defines the sources of information for your verification.

*   **`type`**: The `monetio` dataset name (e.g., `cmaq`, `wrfchem`, `aeronet`, `airnow`).
*   **`kwargs`**: A dictionary of arguments passed to the `monetio` reader's open function.
*   **`zarr_store`**: (Optional) Configuration for VirtualiZarr-based cloud-optimized access.

### VirtualiZarr (Kerchunk / Icechunk)

MDT supports virtualizing large datasets to enable efficient, random access without needing to convert the original files to Zarr. This is particularly useful for large model outputs stored in NetCDF or GRIB format.

*   **`enabled`**: Set to `true` to enable virtualization.
*   **`backend`**: The virtualization engine to use (`kerchunk_json`, `kerchunk_parquet`, `icechunk`, or `zarr`).
*   **`store_path`**: The local or cloud path where the virtual index or Zarr store is located.
*   **`icechunk_url`**: (Required for `icechunk`) The path/URL to the Icechunk repository. This is user/environment specific (do not copy example values literally). Legacy key `icechunk_repo` is still accepted for backward compatibility.
*   **`existing`**: (Optional) If `true`, MDT will attempt to load an existing Zarr or Icechunk store directly instead of generating virtual references.
*   **`zarr_kwargs`**: (Optional) Additional keyword arguments passed to `xarray.open_zarr`.
*   **`max_scan_attempts`**: (Optional) Number of retry attempts when scanning GRIB2 files (default: reader-specific).
*   **`network_timeout`**: (Optional) Network timeout in seconds for remote requests.
*   **`max_concurrent_requests`**: (Optional) Maximum number of concurrent network requests for parallel scanning.

```yaml
data:
  # Example using Kerchunk (JSON)
  cmaq_virtual:
    type: "cmaq"
    kwargs:
      fname: "/path/to/large_cmaq_collection/*.nc"
    zarr_store:
      enabled: true
      backend: "kerchunk_json"
      store_path: "./stores/cmaq_index.json"

  # Example using Icechunk
  gefs_virtual:
    type: "gefs"
    kwargs:
      fname: "s3://noaa-gefs-pds/..."
    zarr_store:
      enabled: true
      backend: "icechunk"
      icechunk_url: "s3://<your-bucket>/<your-gefs-icechunk-repo>"

  # Example pointing to an existing Zarr store (e.g. preprocessed AERONET)
  aeronet_zarr:
    type: "aeronet"  # Type still required by schema
    zarr_store:
      enabled: true
      backend: "zarr"
      existing: true
      store_path: "s3://my-bucket/aeronet-zarr"
```

### Local GRIB2 files

For local GEFS, GFS, or `ncep_grib` inputs, `files` may be a file pattern, a
list of patterns, or a directory containing GRIB files. MDT expands local
patterns in sorted order before loading and reports a clear error when nothing
matches. Remote URLs are passed through to the reader unchanged.

Time normalization is generic. MDT leaves datasets with an ordinary `time`
coordinate unchanged. For forecast datasets, declare coordinate roles under
`kwargs.time_axis`, or use CF `standard_name` metadata. MDT uses valid time for
the pairing `time` axis and retains forecast reference and lead coordinates.
The coordinate values come from the loaded data; MDT does not infer them from
requested date or lead lists.

```yaml
data:
  local_gefs:
    type: "gefs"
    kwargs:
      files: "/data/gefs/2025/08/**/*.grib2"
      filters:
        shortName: "totAOD550"
      time_axis:
        valid_time: [valid_time, time]
        forecast_reference_time: [forecast_reference_time, reference_time, time]
        lead_time: [lead_time, forecast_period, step]
```

Use `sel` to choose cycles or lead values after normalization, for example
`sel: {lead_time: 6}` or a list such as `sel: {lead_time: [0, 3, 6]}`. Numbers
are hours (the same units as the readers' `lead_time` option); strings like
`"6 hours"` also work. Selection also works when
forecast coordinates repeat across cycles: repeated lead times (and repeated
valid times) are matched by value instead of label indexing. Multi-cycle local
GRIB inputs often contain overlapping valid times (one cycle's 24 h forecast
equals the next cycle's analysis); select the leads to analyze so the pairing
`time` axis stays unique.

---

## 2. `pairing` Section

Pairing tasks align model datasets to a target dataset. Use `source` for one model, or `sources` for several models that share the same target.

*   **`source`**: The name of the source dataset (usually a model).
*   **`sources`**: A list of source dataset names (alternative to `source`). The output uses a model dimension, so same-named variables from different models remain distinct.
*   **`target`**: The name of the target dataset (usually observations).
*   **`method`**: The pairing algorithm (`interpolate` or `regrid`).
*   **`kwargs`**: Additional arguments for the pairing function.
*   **`model_dim`**: The model coordinate name for multi-source pairing (defaults to `model`).

For model-to-model comparison using `regrid`, you can use `merge_target: true` to include the target model in the output.

```yaml
pairing:
  gefs_gfs_aeronet:
    sources: [gefs_model, gfs_model]
    target: aeronet_obs
    method: bilinear
    model_dim: model

  # Model vs Obs (Interpolation)
  cmaq_airnow:
    source: "cmaq_output"
    target: "airnow_obs"
    method: "interpolate"

  # Model vs Model (Regridding)
  cmaq_vs_wrf:
    source: "cmaq_output"
    target: "wrfchem_model"  # Target model defines the grid
    method: "regrid"
    kwargs:
      merge_target: true
      suffix_source: "_cmaq"
      suffix_target: "_wrf"
```

---

## 3. `combine` Section

The `combine` section (optional) merges multiple paired datasets into a single dataset. This is useful for comparing multiple model runs against the same observations.

*   **`sources`**: A list of pairing task names to combine.
*   **`dim`**: The name of the new dimension to create (defaults to `model`).

```yaml
combine:
  all_runs:
    sources:
      - pair_run1
      - pair_run2
    dim: model
```

---

## 4. `statistics` Section

Compute verification metrics on paired data.

*   **`input`**: The name of a pairing or data task.
*   **`metrics`**: A list of metric names to compute (e.g., `rmse`, `bias`, `corr`).
*   **`kwargs`**: Arguments passed to the metric functions (e.g., `obs_var`, `mod_var`).

For regional statistics, an explicit `kwargs.dim` uses per-region reductions
so dimensions not listed remain available, for example for `statsmap` plots.
This can take longer than the grouped backend used for regional scalar scores.

```yaml
statistics:
  airnow_stats:
    input: "cmaq_airnow"
    metrics: ["rmse", "bias", "corr"]
    kwargs:
      obs_var: "OZONE"
      mod_var: "OZONE"
```

---

## 5. `plots` Section

Generate visualizations.

*   **`input`**: The name of a pairing, statistics, or data task. Pass a **list**
    to feed one figure from several statistics tasks (used by `scorecard`).
*   **`type`**: The type of plot (e.g. `spatial`, `scatter`, `timeseries`, or one
    of the verification figures below).
*   **`kwargs`**: Arguments passed to the plotting function.
*   **`regions` / `region_mask`**: Optional. Names are resolved by MONET; a
    `{region}` placeholder in `savename` produces one figure per region.

```yaml
plots:
  spatial_cmaq:
    input: "cmaq_airnow"
    type: "spatial"
    kwargs:
      savename: "cmaq_map.png"
```

For static spatial plots (`spatial`, `spatial_bias_scatter`, and
`spatial_contour`), set `kwargs.resolution` to `"110m"`, `"50m"` (the
MONET-plots default), or `"10m"` to select the Natural Earth map scale.
MDT passes this option to the plot constructor so initial map features use
the requested scale. The matching shapefiles must be available locally
when running without network access.

For these static spatial plots, `kwargs.states: true` draws internal
state/province boundaries using `admin_1_states_provinces_lines`, rather
than polygon outlines that duplicate coastlines. A mapping customizes the
line appearance, for example `states: {edgecolor: gray, linewidth: 0.5}`.
The boundary-line shapefile at the selected resolution must also be staged.
When regions are requested for a multi-model spatial plot, each region gets
its own figure with one panel per model; `savename` must contain `{region}`.

### Aggregate verification figures

These five types are built by `mdt.tasks.verification_plots`: MDT assembles the
long-format table and MONET's `monet_plots` classes render it.

| `type` | Input | Purpose |
| --- | --- | --- |
| `scorecard` | statistics task(s) | Region × variable grid of one metric. Colours are scaled per column so kelvin, pascal and m/s can share a figure; cells are annotated with the real value. `value` picks the metric, `x`/`y` the axes, `labels` names each series, `normalize: none` to disable column scaling. |
| `ridgeline` | paired data | Joyplot of the model−observation error distribution per region. `value` is `error`, `obs` or `mod`; `group_dim` defaults to `region`. |
| `radar` | paired data | Normalized skill polygon per region (`monet_plots.verification_metrics.compute_radar_metrics`). `metrics` selects the spokes; `max_points` subsamples large grids. |
| `performance` | paired data | Roebber performance diagram of POD vs success ratio for thresholded events. `thresholds` is the event definition (required) and each threshold becomes one point. |
| `statsmap` | statistics task with `dim` | Map of a *field* statistic, e.g. per-grid-cell RMSE from `kwargs: dim: [time]`. `value` picks the metric. |

Two notes that matter in practice:

*   `scorecard` and `statsmap` consume **statistics results**, so their cells are
    the numbers the run already reported — no second reduction pass.
*   `radar` discards non-finite observation/model pairs before subsampling.
    Models or regions with no valid pairs are skipped with a warning; if none
    remain, the plot task fails with an explicit error.
*   `scorecard` across several variables must scale colours per column: a
    pressure RMSE of 20,000 Pa would otherwise flatten a 3 K temperature RMSE to
    a single shade.

```yaml
plots:
  scorecard_rmse:
    input: [temp_stats, wind_stats]
    type: "scorecard"
    kwargs:
      value: "rmse"
      x: "variable"
      y: "region"
      lower_is_better: true
      labels: {temp_stats: "T2m (K)", wind_stats: "WSPD (m/s)"}
      savename: "scorecard_rmse.png"
  ridge_temp_error:
    input: "pair_obs_model"
    type: "ridgeline"
    kwargs:
      obs_var: "temperature"
      mod_var: "TMP"
      value: "error"
      x_range: [-8.0, 8.0]
      savename: "ridge_temp_error.png"
```

---

## 6. `execution` Section

Configure how and where tasks are executed.

*   **`default_cluster`**: The name of the cluster to use for tasks (defaults to `compute`).
*   **`clusters`**: A dictionary of cluster definitions.
*   **`pairing_mode`**: Local pairing scheduling mode: `serial` (default) runs pairing tasks one at a time; `concurrent` allows independent pairing tasks to run in parallel. Task dependencies are respected in both modes.
*   **`ecflow_poll_interval`**: Seconds between ecFlow status checks (default: `5`; must be positive).
*   **`ecflow_timeout`**: Maximum seconds to wait for an ecFlow suite (default: `86400`, one day). Set to `null` for an unbounded wait.
*   **`ecflow_data_dir`**: Shared POSIX root for intermediate ecFlow task artifacts. Defaults to `<task_script_dir>/<suite_name>/data`; MDT creates a unique run directory beneath it. Every ecFlow execution node must see the same path. Xarray results use Zarr; non-data plot outputs are not handed to downstream tasks.

```yaml
execution:
  pairing_mode: serial  # Use concurrent to run independent pairings in parallel.
  default_cluster: "local_cpu"
  clusters:
    local_cpu:
      mode: "local"
      n_workers: 4
```

---

## Advanced Example: Multiple Models vs. Observations

This example shows how to compare two different models against a single set of observations.

```yaml
data:
  # Load two different model outputs
  cmaq_model:
    type: "cmaq"
    kwargs:
      fname: "cmaq_data.nc"
  wrfchem_model:
    type: "wrfchem"
    kwargs:
      fname: "wrfchem_data.nc"

  # Load observational data
  airnow_obs:
    type: "airnow"
    kwargs:
      fname: "airnow_data.nc"

pairing:
  # Pair each model to the same observations
  pair_cmaq:
    source: "cmaq_model"
    target: "airnow_obs"
    method: "interpolate"
  pair_wrfchem:
    source: "wrfchem_model"
    target: "airnow_obs"
    method: "interpolate"

statistics:
  # Compute stats for each model
  cmaq_stats:
    input: "pair_cmaq"
    metrics: ["rmse", "bias"]
    kwargs:
      obs_var: "OZONE"
      mod_var: "OZONE"
  wrfchem_stats:
    input: "pair_wrfchem"
    metrics: ["rmse", "bias"]
    kwargs:
      obs_var: "OZONE"
      mod_var: "OZONE"

plots:
  # Create comparative spatial plots
  plot_cmaq:
    input: "pair_cmaq"
    type: "spatial"
    kwargs:
      savename: "cmaq_spatial.png"
  plot_wrfchem:
    input: "pair_wrfchem"
    type: "spatial"
    kwargs:
      savename: "wrfchem_spatial.png"
```
