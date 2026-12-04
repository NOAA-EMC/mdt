# Workflow examples

The YAML files in `docs/examples/` provide starting points for common workflows. Install the `examples` extra as described in the [quick start](quick_start.md), then inspect the file before running it. Examples can require network access, credentials, specific dates, writable stores, or site-specific file paths and schedulers.

| Workflow | Configuration | Notes |
| --- | --- | --- |
| GFS vs. ISH-Lite | [gfs_ish_lite.yaml](examples/gfs_ish_lite.yaml) | Surface temperature, local Icechunk store, statistics, and plots. |
| GFS wind vs. ISH-Lite | [gfs_ish_wind.yaml](examples/gfs_ish_wind.yaml) | Surface wind verification. |
| GFS vs. IGRA | [gfs_igra_profile_comparison.yaml](examples/gfs_igra_profile_comparison.yaml) | Profile comparison. |
| GEFS and GCAFS vs. AERONET | [gefs_aeronet.yaml](examples/gefs_aeronet.yaml) | Aerosol optical depth verification. |
| GEFS and ICAP-MME vs. AERONET | [gefs_icap_aeronet_comparison.yaml](examples/gefs_icap_aeronet_comparison.yaml) | Model-to-observation and model-to-model comparisons. |
| GCAFS vs. ERA5 | [gcafs_era5_surface_gaea.yaml](examples/gcafs_era5_surface_gaea.yaml) | Gaea paths and an ERA5 cloud source. |
| GCAFS vs. surface observations | [NDBC](examples/gcafs_met_ndbc_gaea.yaml), [GHCNh](examples/gcafs_met_ghcnh_gaea.yaml), [SURFRAD](examples/gcafs_surfrad_gaea.yaml) | Gaea paths and observation sources; read each file's comments. |
| GCAFS verification | [short](examples/gcafs_verification_short.yaml), [six-month](examples/gcafs_verification_6month.yaml) | Larger configurations with regional masks. |

For example, after adapting the inputs and output location in `gfs_ish_lite.yaml`:

```bash
mdt validate docs/examples/gfs_ish_lite.yaml
mdt run docs/examples/gfs_ish_lite.yaml
```

Validation checks the configuration and task references and reports data-access readiness; it does not guarantee that remote data, credentials, or a scheduler will be available during execution. For fixed-allocation examples and the `mdt prep` / `mdt script` workflow, see [HPC usage](hpc_usage.md).
