# HPC Usage Guide

MDT supports two HPC execution patterns: Dask Jobqueue can submit worker jobs as needed, or a generated Slurm script can run the scheduler, client, and workers inside a fixed allocation. The fixed-allocation workflow also supports a separate data-preparation stage.

Install the `examples` extra as described in the [quick start](quick_start.md). Before submitting a job, copy an example configuration and set your account, scheduler options, Python executable, data paths, shared storage, and network interface. Confirm current resource limits and queue settings with your site. Generated scripts contain absolute paths to the configuration and the Python executable; both must be accessible on the allocated nodes.

## Execution Configuration

The `execution` section of your YAML file controls where and how your tasks run.

```yaml
execution:
  default_cluster: "hera_batch"
  clusters:
    hera_batch:
      mode: "hera"
      account: "my_account"
      walltime: "02:00:00"
```

### Supported NOAA Platforms

MDT provides built-in Dask Jobqueue profiles. These values are starting defaults per worker job, not site guarantees; check and override them for your allocation.

| Platform | `mode` | Scheduler | Default Cores | Default Memory |
| :--- | :--- | :--- | :--- | :--- |
| **Hera** | `hera` | SLURM | 40 | 120GB |
| **Jet** | `jet` | SLURM | 24 | 60GB |
| **Orion** | `orion` | SLURM | 40 | 180GB |
| **Hercules** | `hercules` | SLURM | 80 | 250GB |
| **Gaea** | `gaea` | SLURM | 36 | 120GB |
| **Ursa** | `ursa` | SLURM | 36 | 120GB |
| **WCOSS2** | `wcoss2` | PBS | 128 | 256GB |

### Generic Schedulers

If you are on a platform not listed above, you can use generic scheduler modes:
*   `slurm`
*   `pbs`
*   `lsf`

## Customizing Cluster Parameters

You can override any platform default by providing additional keys in the cluster configuration. These are passed directly to the underlying `dask-jobqueue` cluster class (e.g., `SLURMCluster` or `PBSCluster`).

```yaml
execution:
  clusters:
    custom_jet:
      mode: "jet"
      cores: 12
      memory: "30GB"
      job_extra_directives: ["--qos=windfall"]
```

## Assigning Tasks to Specific Clusters

MDT allows you to run different tasks on different clusters within the same workflow. For example, you might want to load data on a local cluster but perform heavy pairing and statistics on an HPC cluster.

```yaml
data:
  obs_data:
    type: "airnow"
    cluster: "local"  # Run locally
    kwargs:
      fname: "obs.nc"

pairing:
  heavy_pairing:
    source: "model_data"
    target: "obs_data"
    cluster: "hera_batch"  # Run on HPC
    method: "regrid"
```

If no `cluster` is specified for an analysis task, it uses the `default_cluster` in `execution`. Data-loading tasks default to the service cluster; specify `cluster` explicitly when needed.

## Gaea C6 Data Transfer Nodes (DTNs)

See [the Gaea DTN example](examples/gefs_aeronet_gaea_dtn.yaml) for a configuration to adapt. Its account, paths and scheduler settings are site-specific. In the environment used for that example:

- DTNs are reached through the SLURM federation cluster `es`, partition `dtn_f5_f6`, QoS `dtn`. Use `job_extra_directives: ["-M es", "--qos=dtn", "--constraint=f6"]` to land on the DTNs with `/gpfs/f6` mounted.
- The `dtn` QoS had a 4-CPU per-job limit and a 50-CPU per-user limit. Check current limits before submitting; oversized jobs can remain pending. Use multiple small worker jobs (`workers: N` with `cores: 4`) when permitted.
- `execution.dask_interface: "hsn0"` selects the Slingshot interface for scheduler and worker communication. Confirm that the interface is present and reachable on your launch and worker nodes.

## Two-Stage Workflow: Prep + Fixed Allocation

For fixed compute allocations, prepare data on a node with access to the sources, then run the analysis on allocated nodes. Start with [the Gaea prep example](examples/gefs_aeronet_gaea_prep.yaml). Its model and observation dates differ; choose overlapping data and update its paths and allocation settings for your run.

### Stage 1 — Prepare data (`mdt prep`)

Run where external data access exists (a DTN or service node), either interactively:

```bash
mdt prep docs/examples/gefs_aeronet_gaea_prep.yaml
```

or as a batch job on a DTN (sized from `execution.prep_allocation`; the Gaea
example defaults to the dtn QoS 4-CPU/job cap):

```bash
mdt script docs/examples/gefs_aeronet_gaea_prep.yaml --stage prep -o run_prep.slurm
sbatch run_prep.slurm
```

- Executes only the data-retrieval/preparation stages; pairing, statistics and plots never run here.
- **Storage policy**: remote sources (S3/web) are downloaded and materialized as real local zarr data — the compute stage never touches the remote source. Local sources (files already on shared storage) use icechunk *virtual references* (byte-range pointers, no copy) when a `zarr_store` with `backend: icechunk` is configured.
- Persists every dataset with a completeness manifest (`<store>.mdt-prep.json`).
- Local-file Icechunk references require the source files to remain accessible and unchanged on the compute nodes. The `examples` extra includes MONETIO's Icechunk and VirtualiZarr dependencies.
- Idempotent: complete stores covering the requested dates are reused (`cached`); `--force` re-retrieves everything.
- Interrupt-safe: an interrupted store stays `incomplete` and is re-prepared on the next run, never served as a complete cache.
- By default, prep uses local Dask workers at the launch point rather than the configured compute clusters. Check the DTN QoS limits when running prep as a batch job.

### Stage 2 — Compute inside a fixed allocation

Generate and submit the allocation script:

```bash
mdt script docs/examples/gefs_aeronet_gaea_prep.yaml --stage compute -o run_analysis.slurm
sbatch run_analysis.slurm
```

The Gaea example requests one C6 node with `ntasks_per_node: 48` and
`cpus_per_task: 4`: 46 tasks run workers and two run the scheduler and client.
Adjust worker count and memory for your data and allocation. The total task
count must be at least three.

The script requests the resources in `execution.allocation` and runs `srun -n <ntasks> python -m mdt.allocation <config>`. Inside the allocation, dask-jobqueue's **SLURMRunner** bootstraps the whole workload: task 0 = Dask scheduler, task 1 = client (executes the DAG), remaining tasks = workers — coordinated through a `scheduler-<jobid>.json` file on shared storage. **Zero additional batch jobs are submitted**, and all loads are served from the prepared stores; a missing/incomplete store fails fast with a message naming the dataset and pointing back to `mdt prep`.

For an interactive smoke test, set your account and Python executable, request an allocation using your site's current partition, then launch from within it:

```bash
account=your_project
mdt_python=/path/to/mdt/env/bin/python
salloc -M c6 -p batch -A "$account" -N 1 --ntasks=4 --cpus-per-task=8 -t 00:30:00
srun -n 4 "$mdt_python" \
     -m mdt.allocation docs/examples/gefs_aeronet_gaea_prep.yaml
```

Notes:
- `nodes * ntasks_per_node` must be >= 3 (scheduler + client + at least one worker).
- Keep `dask_interface: hsn0` on Gaea; the scheduler now runs *inside* the allocation, so login-node reachability is no longer involved.
- You can also use your own allocation script — `mdt.allocation` only needs the SLURM environment and the config path.
- The elastic mode (`SLURMCluster` worker jobs, previous section) remains available unchanged for sites that allow per-worker submissions.

## Prefect State on Network File Systems

Prefect's ephemeral server keeps a SQLite database in `PREFECT_HOME` (default `~/.prefect`). On NFS home directories, SQLite WAL locking is unreliable and the database can corrupt (symptoms: `sqlite3.DatabaseError: file is not a database`, repeated `prefect.server.events.triggers` errors, or "Timed out while attempting to connect to ephemeral Prefect API server"). Keep Prefect state on node-local disk:

```bash
export PREFECT_HOME=/tmp/prefect-mdt-$USER
mdt run workflow.yaml
```

If the default database is already corrupted, stop the processes using it and back it up before moving it aside. Prefect creates a new database on the next run; prior state remains in the backup.

### Bounded, lazy verification in a fixed allocation

Use [the GFS/ISH-Lite pilot](examples/gfs_ish_lite_gaea_bounded.yaml) to enable
`execution.bounded_run` with the same prep/compute commands above. Set the
project account, paths, and a per-worker memory budget sized for the actual
worker density and node RAM. Use site-approved local spill storage and a
shared filesystem for `checkpoint_dir`. If supplying your own Slurm script,
set `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, and
`NUMEXPR_NUM_THREADS` to 1 before launching Python. The generated script does
this for bounded runs.

Pairing builds lazy graphs for disjoint observation time windows and reads the
model halo needed for matching across window boundaries. The driver schedules
each window's Zarr write through the shared Dask cluster. Once the write
finishes, MDT atomically publishes the checkpoint. A rerun with the same
prepared inputs and pairing configuration reuses it. Keep the files behind
local Icechunk references immutable for the lifetime of the prepared inputs.
Use a new checkpoint directory after changing the pairing software or its
dependencies. An interrupted write is ignored on restart. Hidden attempt directories can
be removed when their jobs have ended.

The pilot supports merged nearest or bilinear matching of one forecast stream
against one observation dataset per pairing. Use a finite `time_tolerance`
and an increasing, unique model valid-time index. Select a single lead when
forecast cycles overlap on the valid-time axis. For fixed-location xarray
observations, set `interp_time: true`. Validate the chosen pairing backend
with a short run before scaling the date range.

Increase the Slurm node count to give admitted lazy graphs more execution
capacity. The stage limits cap active pipelines and figure groups. They do not
reserve workers by stage. The pilot defaults are two active pairing windows,
two statistics groups, and one plot group. Unweighted RMSE, MSE, MAE, and MB
with basic options use MONET's lazy reductions over the checkpointed series.
Other metrics and sample-based figures use their existing exact calculations,
subject to the per-worker input size check. A group that exceeds that budget
needs a smaller or more selective input or a memory-suitable allocation.

For a statistics or plot group with a single dataset input, set
`kwargs.input_variables` to the fields it needs (including weights or
grouping labels when used). MDT projects those variables before applying the
worker input size check.

Bounded runs stream ordinary local Zarr exports through Dask in chunks and
allow one export at a time. The driver publishes the result after the write
completes. Object-valued data that needs normalization and other save
backends still use the guarded worker path. A saved plot with no downstream
consumer releases its Matplotlib figures after rendering.

### Verify multiple GFS forecast leads

The [two-lead GFS/ISH-Lite pilot](examples/gfs_ish_lite_gaea_forecast_leads.yaml)
requests +0 h and +24 h forecasts. Under the pairing, set `forecast_leads`
to unique, nonnegative duration strings in whole seconds and set
`kwargs.time_tolerance` to a finite, nonnegative duration. Select the same
leads in the model reader. MDT uses nearest-time matching with the requested
nearest or bilinear spatial method. The pairing requires one deterministic
forecast dataset and one fixed-station observation dataset. Omit
`interp_time` for this pairing. The lead pilot requires MONET's
`pair(..., time_match="nearest")` API, present in the MONET revision recorded
in MDT's lockfile.

Prep preserves each forecast's initialization, lead, and valid time. Valid
times may coincide across leads, and each lead needs unique valid times.
The exported pairs use observation time as their index and include
`matched_forecast_reference_time`, `matched_forecast_lead_time`,
`matched_forecast_valid_time`, and `forecast_time_offset`. The offset is the
matched forecast valid time minus the observation time. A match exactly at the
tolerance is accepted. Rows outside the tolerance are counted in the
`mdt_pairing` dataset attribute. The statistics CSV's `n` counts finite
forecast/observation samples over the metric dimensions, including each valid
station separately. Missing station values can reduce `n` without changing
the number of matched time rows.

Each lead gets its own checkpoints and explicitly named products. For example,
the pilot writes `gfs_ish_lead_stats__lead-0s.csv` and
`gfs_ish_lead_stats__lead-86400s.csv`, with the same suffixes on the plots and
paired Zarr exports. All leads share the same allocation and stage limits.
The bounded-run log reports the observed peak pairing concurrency.

Set the account, node-local spill directory, shared output and checkpoint
paths, and per-worker memory limit in a copy of the pilot. From a data-access
node, prepare the inputs and generate the compute script.

```bash
mdt prep gfs_ish_lite_gaea_forecast_leads.yaml
mdt script gfs_ish_lite_gaea_forecast_leads.yaml --stage compute -o run_forecast_leads.slurm
sbatch run_forecast_leads.slurm
```

For the first Gaea validation, compare each lead's matched records, timing
provenance, time-row exclusions, sample count, RMSE and mean bias against a
whole-period MONET run for that lead with the same tolerance. Repeat the
compute stage with the same inputs, pairing options and checkpoint directory
to check reuse. To compare two allocation sizes, use separate checkpoint
directories for the first run at each size. Record the node and worker
counts, peak worker and node RSS, Dask spill, and elapsed walltime alongside
each comparison. The allocation values in the example are starting settings.
The [single-lead pilot](examples/gfs_ish_lite_gaea_bounded.yaml) remains available.

#### Prepare local NetCDF forecasts with missing initialization metadata

If each file has CF-decodable valid times but omits the forecast initialization,
supply one UTC initialization per file in a JSON manifest. This example
assumes the YAML is next to the `input/` directory and the manifest is
`input/forecast_manifest.json`.

```json
{
  "gfs_20230806_00.nc": {"forecast_reference_time": "2023-08-06T00:00:00Z"},
  "gfs_20230807_00.nc": {"forecast_reference_time": "2023-08-07T00:00:00Z"}
}
```

```yaml
data:
  gfs_model:
    type: gfs
    kwargs:
      files: [input/gfs_20230806_00.nc, input/gfs_20230807_00.nc]
      forecast_manifest: input/forecast_manifest.json
```

The manifest setting resolves relative to the YAML file. File keys in the
manifest resolve relative to the manifest itself or can be absolute paths.
Resolve the YAML's `files` from the launch directory or use absolute paths.
During prep, MDT derives each record's lead from the decoded valid time and
manifest initialization and writes all three coordinates to the prepared
store. Keep the manifest readable by the run driver for cache validation and
re-run prep after editing it. During compute, workers read the prepared
store rather than opening the original NetCDF files.
