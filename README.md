# Model Development Tool (MDT)

[![License: CC0-1.0](https://img.shields.io/badge/License-CC0_1.0-lightgrey.svg)](LICENSE)
[![Docs](https://img.shields.io/badge/docs-GitHub%20Pages-blue)](https://NOAA-EMC.github.io/mdt/)
[![Disclaimer](https://img.shields.io/badge/disclaimer-read%20first-yellow)](DISCLAIMER.md)

The Model Development Tool (MDT) runs environmental model verification workflows defined in YAML using the MONET ecosystem.

## Features

- Define data loading, pairing, statistics, and plots in YAML.
- Run workflows with Prefect, Dask, or ecFlow.
- Use local resources or supported HPC schedulers.

## Installation

MDT requires Python 3.11+. We recommend using a Conda/Mamba environment.

GRIB2 VirtualiZarr/Icechunk ingestion with inline references requires Python
3.12+. The lockfile selects compatible VirtualiZarr and Icechunk 2.4.1+ versions
on these interpreters; Python 3.11 retains the older dependencies for other uses.
The `dask` extra also constrains Bokeh below 3.10 because the locked Distributed
version uses the synchronous dashboard shutdown API.

```bash
# Create and activate environment
mamba create -n mdt -c conda-forge python=3.12 uv c-compiler cxx-compiler fortran-compiler mpich proj
mamba activate mdt

# Install MDT using the committed lockfile
git clone https://github.com/NOAA-EMC/mdt.git
cd mdt
uv sync --active --frozen --extra prefect --extra examples --inexact
```

The base install (`pip install -e .`) includes MDT's core dependencies. Add `prefect` for the Prefect runner and `examples` for distributed execution, GRIB2, and cloud data access. The `dask` extra is also available independently; add `--extra dev` for development or `--extra docs` to build the documentation. MDT does not publish an `ecflow` extra. ecFlow Python bindings and the client are supplied by the operational environment where the ecFlow server runs.

## Quick Start

1. **Generate a template configuration:**
   ```bash
   mdt template -o my_config.yaml
   ```

2. **Edit `my_config.yaml`** to replace the placeholder paths, variables, and output names with your own.

3. **Validate your configuration:**
   ```bash
   mdt validate my_config.yaml
   ```

4. **Run the workflow:**
   ```bash
   mdt run my_config.yaml
   ```

## CLI Usage

```bash
mdt --help
```

- `mdt run <config>`: Execute a verification workflow.
- `mdt validate <config>`: Check a configuration file for errors.
- `mdt template`: Generate a sample configuration file.
- `--version`: Show MDT version.
- `--debug`: Enable debug logging and show full stack traces.

## Documentation

See the [quick start](https://NOAA-EMC.github.io/mdt/quick_start/) for installation details and the [workflow examples](https://NOAA-EMC.github.io/mdt/examples/) for configurations to adapt. Validation checks configuration and task references; access to data and credentials is still needed at run time.
