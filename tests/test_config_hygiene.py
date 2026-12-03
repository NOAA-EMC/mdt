"""Config hygiene tests (feature 002 FR-016, contracts/config.md §1-2)."""

import textwrap

import pytest

from mdt.config import ConfigParser


def _write(tmp_path, text):
    """Write a YAML config and return its path."""
    path = tmp_path / "config.yaml"
    path.write_text(textwrap.dedent(text))
    return path


def test_duplicate_dataset_key_rejected(tmp_path):
    """The user's draft defect: duplicated dataset blocks must fail loudly."""
    path = _write(
        tmp_path,
        """
        data:
          gcafs_met_model:
            type: gefs
            kwargs: {files: "a.grib2"}
          gcafs_met_model:
            type: gefs
            kwargs: {files: "b.grib2"}
        """,
    )
    with pytest.raises(ValueError, match="duplicate key 'gcafs_met_model'"):
        ConfigParser(path)


def test_duplicate_nested_key_rejected(tmp_path):
    """Duplicate keys at any mapping level are rejected with a line number."""
    path = _write(
        tmp_path,
        """
        data:
          obs:
            type: aeronet
            kwargs:
              start_date: "2026-05-01"
              start_date: "2026-05-02"
        """,
    )
    with pytest.raises(ValueError, match="duplicate key 'start_date' at line"):
        ConfigParser(path)


def test_shared_store_rejected(tmp_path):
    """Two datasets writing one icechunk store must fail naming both."""
    path = _write(
        tmp_path,
        """
        data:
          model_a:
            type: gefs
            kwargs: {files: "a.grib2"}
            zarr_store: {enabled: true, backend: icechunk, icechunk_url: "./zarr_stores/shared"}
          model_b:
            type: gefs
            kwargs: {files: "b.grib2"}
            zarr_store: {enabled: true, backend: icechunk, icechunk_url: "./zarr_stores/shared/"}
        """,
    )
    with pytest.raises(ValueError, match="'model_a' and 'model_b' write to the same store"):
        ConfigParser(path)


def test_openaq_requires_selection(tmp_path):
    """OpenAQ family without siteid/country/provider is rejected."""
    path = _write(
        tmp_path,
        """
        data:
          openaq_obs:
            type: openaq_aws
            family: openaq
            kwargs: {dates: ["2026-05-01"]}
        """,
    )
    with pytest.raises(ValueError, match="requires at least one selection"):
        ConfigParser(path)


def test_openaq_with_siteid_valid(tmp_path):
    """Explicit site lists satisfy the selection requirement."""
    path = _write(
        tmp_path,
        """
        data:
          openaq_obs:
            type: openaq_aws
            family: openaq
            options: {siteid: ["17"], dates: ["2026-05-01"]}
        """,
    )
    config = ConfigParser(path)
    assert config.data["openaq_obs"]["family"] == "openaq"


def test_unknown_family_lists_registry(tmp_path):
    """Unknown family names produce an error listing known families."""
    path = _write(
        tmp_path,
        """
        data:
          obs:
            type: openaq_aws
            family: bogus
        """,
    )
    with pytest.raises(ValueError, match="Unknown family 'bogus'.*openaq"):
        ConfigParser(path)


def test_ceres_neither_files_nor_substitute_rejected(tmp_path):
    """FR-024: requesting CERES with no files and no substitute names the gap."""
    path = _write(
        tmp_path,
        """
        data:
          ceres_obs:
            type: ceres_local
            family: ceres_local
        """,
    )
    with pytest.raises(ValueError, match="no native CERES reader"):
        ConfigParser(path)


def test_ceres_with_files_valid(tmp_path):
    """User-provided CERES files satisfy the reader-gap gate."""
    path = _write(
        tmp_path,
        """
        data:
          ceres_obs:
            type: ceres_local
            family: ceres_local
            options: {files: "/data/ceres_syn1deg.nc"}
        """,
    )
    config = ConfigParser(path)
    assert config.data["ceres_obs"]["family"] == "ceres_local"


def test_ceres_substitute_must_be_merra2_radiation(tmp_path):
    """A substitute must reference a merra2 radiation/flux dataset."""
    bad = _write(
        tmp_path,
        """
        data:
          merra2_met:
            type: merra2
            options: {dates: ["2026-05-01"], product: inst1_2d_asm_Nx}
          ceres_obs:
            type: ceres_local
            family: ceres_local
            substitute: merra2_met
        """,
    )
    with pytest.raises(ValueError, match="radiation/flux product"):
        ConfigParser(bad)


def test_ceres_substitute_unknown_dataset_rejected(tmp_path):
    """A substitute referencing a nonexistent dataset is rejected."""
    path = _write(
        tmp_path,
        """
        data:
          ceres_obs:
            type: ceres_local
            family: ceres_local
            substitute: does_not_exist
        """,
    )
    with pytest.raises(ValueError, match="unknown dataset"):
        ConfigParser(path)


def test_ceres_valid_substitute_accepted(tmp_path):
    """A merra2 radiation-product substitute is accepted."""
    path = _write(
        tmp_path,
        """
        data:
          merra2_rad:
            type: merra2
            options: {dates: ["2026-05-01"], product: tavg1_2d_rad_Nx}
          ceres_obs:
            type: ceres_local
            family: ceres_local
            substitute: merra2_rad
        """,
    )
    config = ConfigParser(path)
    assert config.data["ceres_obs"]["substitute"] == "merra2_rad"


def test_legacy_config_unchanged(tmp_path):
    """Datasets without a family key keep legacy behavior (FR-012)."""
    path = _write(
        tmp_path,
        """
        data:
          model:
            type: gefs
            kwargs: {files: "a.grib2"}
          obs:
            type: aeronet
            kwargs: {start_date: "2026-05-01", end_date: "2026-05-02"}
        """,
    )
    config = ConfigParser(path)
    assert "model" in config.data
