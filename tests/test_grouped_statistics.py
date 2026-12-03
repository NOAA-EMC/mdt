"""Grouped statistics tests (feature 002 FR-010, data-model.md §6, SC-003)."""

import numpy as np
import pytest
import xarray as xr

from mdt.tasks.statistics import compute_statistics


def _level_pair_ds():
    """Paired data on two pressure levels with known per-level errors."""
    obs = np.array([[1.0, 2.0, 3.0], [10.0, 10.0, 10.0]])
    mod = np.array([[2.0, 3.0, 4.0], [12.0, 12.0, np.nan]])
    return xr.Dataset(
        {"obs": (("level", "time"), obs), "mod": (("level", "time"), mod)},
        coords={"level": [850.0, 500.0], "time": [0, 1, 2]},
    )


def test_group_by_level_reports_per_level(tmp_path):
    """Each level gets its own column; values are not aggregated across levels."""
    savename = str(tmp_path / "stats.md")
    results = compute_statistics(
        "era5_stats",
        ["mb"],
        _level_pair_ds(),
        {"obs_var": "obs", "mod_var": "mod", "group_by": "level", "savename": savename},
    )
    assert set(results) == {"level=850.0", "level=500.0"}
    text = (tmp_path / "stats.md").read_text()
    assert "level=850.0" in text
    assert "level=500.0" in text
    # MB at 850 = +1 everywhere; at 500 = +2 on the two valid pairs.
    assert "1.0000" in text
    assert "2.0000" in text


def test_group_by_level_includes_sample_counts(tmp_path):
    """Mandatory n row counts valid obs/model pairs per group (SC-003)."""
    savename = str(tmp_path / "stats.md")
    results = compute_statistics(
        "era5_stats",
        ["mb"],
        _level_pair_ds(),
        {"obs_var": "obs", "mod_var": "mod", "group_by": "level", "savename": savename},
    )
    assert int(results["level=850.0"]["n"]) == 3
    assert int(results["level=500.0"]["n"]) == 2  # NaN model pair excluded
    assert "| n |" in (tmp_path / "stats.md").read_text()


def test_group_by_missing_key_names_candidates():
    """A grouping key absent from the data fails with the searched names."""
    with pytest.raises(ValueError, match="group_by 'level' not found"):
        compute_statistics("s", ["mb"], _level_pair_ds().drop_dims("level"), {"group_by": "level"})


def test_group_by_band_alias():
    """Band grouping resolves the band coordinate."""
    ds = xr.Dataset(
        {"obs": ("band", [1.0, 5.0]), "mod": ("band", [2.0, 7.0])},
        coords={"band": ["1000-850", "500-250"]},
    )
    results = compute_statistics("s", ["mb"], ds, {"obs_var": "obs", "mod_var": "mod", "group_by": "band"})
    assert set(results) == {"band=1000-850", "band=500-250"}


def test_era5_family_registered():
    """ERA5 uses anonymous public archives with variables required."""
    from mdt.families import get_family

    spec = get_family("era5")
    assert spec.reader == "era5"
    assert spec.pairing_kind == "gridded"
    assert spec.default_kwargs["source"] == "aws"
    assert spec.required_options == ("variables",)
    assert spec.probe({}).state == "ready"
