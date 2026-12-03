"""CERES generic gridded ingestion + substitute labeling (FR-024)."""

import numpy as np
import pytest
import xarray as xr

from mdt.tasks.data import _load_generic_gridded, load_data


def _ceres_file(path, *, with_flux=True, with_time=True):
    """Write a small CERES-like gridded NetCDF."""
    data = {}
    coords = {"lat": [10.0, 20.0], "lon": [100.0, 110.0]}
    if with_flux:
        data["toa_sw_all_mon"] = (("lat", "lon"), np.array([[100.0, 110.0], [120.0, 130.0]]))
    if with_time:
        coords["time"] = [np.datetime64("2026-05-01")]
    ds = xr.Dataset(data, coords=coords)
    ds.to_netcdf(path)


def test_generic_gridded_valid(tmp_path):
    """A valid CERES-like file loads with time/space/flux present."""
    path = tmp_path / "ceres.nc"
    _ceres_file(path)
    ds = _load_generic_gridded("ceres_obs", {"files": str(path), "variables": ["toa_sw_all_mon"]})
    assert "toa_sw_all_mon" in ds
    assert "time" in ds.coords


def test_generic_gridded_missing_variable_named(tmp_path):
    """A file lacking the requested flux variable fails naming it (FR-024)."""
    path = tmp_path / "ceres.nc"
    _ceres_file(path, with_flux=False)
    with pytest.raises(ValueError, match="requested radiation variable"):
        _load_generic_gridded("ceres_obs", {"files": str(path), "variables": ["toa_sw_all_mon"]})


def test_generic_gridded_missing_time_named(tmp_path):
    """A file without a time coordinate fails naming the missing item."""
    path = tmp_path / "ceres.nc"
    _ceres_file(path, with_time=False)
    with pytest.raises(ValueError, match="time coordinate"):
        _load_generic_gridded("ceres_obs", {"files": str(path)})


def test_generic_gridded_no_files_names_gap(tmp_path):
    """No files raises the CERES reader-gap message."""
    with pytest.raises(ValueError, match="no native CERES reader"):
        _load_generic_gridded("ceres_obs", {})


def test_generic_gridded_missing_path(tmp_path):
    """A non-matching file pattern fails with a clear error."""
    with pytest.raises(FileNotFoundError, match="no files found"):
        _load_generic_gridded("ceres_obs", {"files": str(tmp_path / "absent*.nc")})


def test_load_data_routes_ceres_local(tmp_path):
    """load_data dispatches ceres_local through generic ingestion (no monetio)."""
    path = tmp_path / "ceres.nc"
    _ceres_file(path)
    ds = load_data("ceres_obs", "ceres_local", {"files": str(path), "variables": ["toa_sw_all_mon"]})
    assert "toa_sw_all_mon" in ds


def test_substitute_dag_resolution(tmp_path):
    """A CERES substitute aliases the merra2 load; pairing records the role."""
    import textwrap

    from mdt.config import ConfigParser
    from mdt.dag import DAGBuilder

    path = tmp_path / "wf.yaml"
    path.write_text(
        textwrap.dedent(
            """
            data:
              gcafs_rad:
                type: gefs
                kwargs: {files: "a.grib2"}
              merra2_rad:
                type: merra2
                kwargs: {dates: ["2026-05-01"], product: tavg1_2d_rad_Nx}
              ceres_obs:
                type: ceres_local
                family: ceres_local
                substitute: merra2_rad
            pairing:
              pair_rad:
                source: gcafs_rad
                target: ceres_obs
                method: bilinear
            """
        )
    )
    dag = DAGBuilder(ConfigParser(path)).build()
    # No separate load node for the substitute alias.
    assert "load_ceres_obs" not in dag.nodes
    assert "load_merra2_rad" in dag.nodes
    pair = dag.nodes["pair_pair_rad"]
    assert pair["reference_role"] == "substitute"
    assert pair["reference_source"] == "merra2_rad"
    assert pair["target_name"] == "merra2_rad"  # resolved for engine matching


def test_substitute_stats_labeled(tmp_path):
    """Stats on a substitute reference are labeled, never presented as obs."""
    from mdt.tasks.statistics import _save_statistics

    paired = xr.Dataset({"obs": ("x", [1.0]), "mod": ("x", [2.0])})
    paired.attrs["reference_role"] = "substitute"
    paired.attrs["reference_source"] = "merra2_rad"
    savename = str(tmp_path / "rad_stats.md")
    _save_statistics("rad", {"mb": xr.DataArray(1.0)}, savename, reference_role="substitute", reference_source="merra2_rad")
    text = (tmp_path / "rad_stats.md").read_text()
    assert "substitute reference: merra2_rad" in text
    assert "not the requested observations" in text
