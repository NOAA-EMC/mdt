# Quick start

Install MDT, then create a configuration for your data. MDT requires Python 3.11 or newer. The commands below use Mamba and install the dependencies for the documented examples, including `grib2io` for GRIB2 data.

## Install

```bash
mamba create -n mdt -c conda-forge python=3.11 uv c-compiler cxx-compiler fortran-compiler mpich proj
mamba activate mdt
git clone https://github.com/NOAA-EMC/mdt.git
cd mdt
uv sync --active --frozen --extra prefect --extra examples --inexact
```

`--active` uses the activated environment; `--inexact` retains packages installed by Mamba. The lockfile records exact Python dependency revisions. Building AXIS requires a C++ compiler and MPI development headers; use your site's supported toolchain on an HPC system. MDT uses the grib2io portable-install branch, which builds its GRIB libraries when needed. The source build also requires curl, zlib headers, and network access.

The `examples` extra adds distributed Dask, GRIB2, regional masks, and cloud storage support. The `prefect` extra supplies the default workflow runner. Add `--extra dev` for development or `--extra docs` to build the documentation. ecFlow bindings and the client must be supplied separately by the operational environment.

## Configure and run

Generate a starting file:

```bash
mdt template -o my_config.yaml
```

Edit `my_config.yaml` to use your data sources, paths, variables, and output names. The generated file contains placeholder paths and variables; it is not ready to run unchanged. Then validate and run it:

```bash
mdt validate my_config.yaml
mdt run my_config.yaml
```

Validation checks the configuration and task references and reports data-access readiness. A successful validation does not guarantee that data or credentials will be available at run time. See [workflow examples](examples.md) for complete configurations to adapt and the [YAML reference](yaml_format.md) for available options.

The default orchestrator is Prefect, and local pairing runs serially by default. Set `execution.pairing_mode: concurrent` to allow independent pairing tasks to run in parallel. For fixed allocations, scheduling, and data staging, see [HPC usage](hpc_usage.md).
