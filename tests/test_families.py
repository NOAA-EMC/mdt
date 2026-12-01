"""Family registry tests (feature 002, data-model.md §1-2)."""

import pytest

from mdt.families import (
    FamilySpec,
    Readiness,
    get_family,
    known_families,
    register_family,
    translate_options,
)


def test_family_spec_rejects_bad_access_enum():
    """FamilySpec.access must be a known access mode."""
    with pytest.raises(ValueError, match="access"):
        FamilySpec(name="x", reader="r", access="magic", pairing_kind="point")


def test_family_spec_rejects_bad_pairing_kind():
    """FamilySpec.pairing_kind must be a known kind."""
    with pytest.raises(ValueError, match="pairing_kind"):
        FamilySpec(name="x", reader="r", access="anonymous", pairing_kind="telepathy")


def test_family_spec_requires_unit_table_completeness():
    """Every alias target needs a canonical_units entry."""
    with pytest.raises(ValueError, match="canonical_units"):
        FamilySpec(
            name="x",
            reader="r",
            access="anonymous",
            pairing_kind="point",
            variable_aliases={"raw": "canonical"},
        )


def test_duplicate_registration_rejected():
    """Family names are unique (data-model.md §1)."""
    with pytest.raises(ValueError, match="already registered"):
        register_family(get_family("openaq"))


def test_unknown_family_lists_known_names():
    """Resolution errors list the registry keys (contracts/config.md §2)."""
    with pytest.raises(ValueError, match="openaq"):
        get_family("nope")


def test_openaq_defaults_and_selection():
    """OpenAQ entry uses the anonymous archive reader and requires selection."""
    spec = get_family("openaq")
    assert spec.reader == "openaq_aws"
    assert spec.access == "anonymous"
    assert spec.require_selection
    assert "siteid" in spec.selection_keys
    assert spec.default_kwargs["wide_fmt"] is True
    assert "openaq" in known_families()


def test_translate_options_precedence():
    """Explicit kwargs > options > family defaults."""
    spec = get_family("openaq")
    details = {"options": {"siteid": ["17"], "wide_fmt": False}, "kwargs": {"wide_fmt": True}}
    merged = translate_options(spec, details)
    assert merged["siteid"] == ["17"]
    assert merged["wide_fmt"] is True  # kwargs wins over options
    assert merged["as_xarray"] is True  # default preserved


def test_readiness_state_enum():
    """Readiness.state is ready|gated only."""
    with pytest.raises(ValueError, match="state"):
        Readiness("openaq", "maybe", "why")


def test_anonymous_family_always_ready():
    """Anonymous families probe ready without credentials."""
    result = get_family("openaq").probe({})
    assert result.state == "ready"


def test_earthdata_probe_gated_without_netrc(tmp_path, monkeypatch):
    """Earthdata probes gate on a missing netrc and carry a provisioning hint."""
    from mdt.families import _earthdata_probe

    monkeypatch.setenv("NETRC", str(tmp_path / "absent-netrc"))
    probe = _earthdata_probe("merra2", "create ~/.netrc ...", allow_userpass=True)
    result = probe({})
    assert result.state == "gated"
    assert "netrc" in (result.hint or "")
    # merra2-style username/password options satisfy readiness
    assert probe({"username": "u", "password": "p"}).state == "ready"


def test_earthdata_probe_ready_with_netrc(tmp_path, monkeypatch):
    """A netrc with the Earthdata machine makes the probe ready."""
    from mdt.families import _earthdata_probe

    netrc = tmp_path / "netrc"
    netrc.write_text("machine urs.earthdata.nasa.gov login u password p\n")
    netrc.chmod(0o600)
    monkeypatch.setenv("NETRC", str(netrc))
    assert _earthdata_probe("imerg", "hint")({}).state == "ready"


def test_local_files_probe():
    """Local-provisioning families gate until files are configured."""
    from mdt.families import _local_files_probe

    probe = _local_files_probe("iagos", "provide files")
    assert probe({}).state == "gated"
    assert probe({"files": "/data/flight.nc"}).state == "ready"


# --- US1/US4: family conventions (units, derivations) and period routing ---


def test_ish_and_ndbc_registered():
    """Surface-station families use anonymous readers and require selection."""
    ish = get_family("ish")
    assert ish.reader == "ish_lite"
    assert ish.require_selection
    assert "box" in ish.selection_keys
    ndbc = get_family("ndbc")
    assert ndbc.reader == "ndbc"
    assert ndbc.selection_keys == ("stations",)


def test_surfrad_solrad_registered_with_qc():
    """Radiation families require sites and mask flagged fluxes with counts."""
    import json

    import numpy as np
    import xarray as xr

    from mdt.families import apply_family_conventions

    for name in ("surfrad", "solrad"):
        spec = get_family(name)
        assert spec.access == "anonymous"
        assert spec.required_options == ("sites",)

    ds = xr.Dataset(
        {
            "ghi": ("time", [100.0, 200.0, 300.0]),
            "dw_solar_flag": ("time", [0, 1, 0]),
        },
        coords={"time": [0, 1, 2]},
    )
    out = apply_family_conventions(ds, get_family("surfrad"))
    assert np.isnan(out["ghi"].values[1])  # flagged sample masked
    assert out["ghi"].values[0] == 100.0
    assert out["ghi"].attrs["units"] == "W m-2"
    qc = json.loads(out.attrs["mdt_qc"])
    assert qc["excluded_by_flag"]["ghi"] == 1


def test_ghrsst_ocean_mask_counts_land():
    """GHRSST restricts SST to ocean (mask==1) and counts excluded land cells."""
    import json

    import numpy as np
    import xarray as xr

    from mdt.families import apply_family_conventions

    ds = xr.Dataset(
        {
            "analysed_sst": (("y", "x"), [[290.0, 291.0], [292.0, 293.0]]),
            "mask": (("y", "x"), [[1, 2], [1, 1]]),
        },
        coords={"y": [0.0, 1.0], "x": [0.0, 1.0]},
    )
    ds["analysed_sst"].attrs["units"] = "kelvin"
    out = apply_family_conventions(ds, get_family("ghrsst"))
    assert "sea_surface_temperature" in out  # alias applied
    assert np.isnan(out["sea_surface_temperature"].values[0, 1])  # land masked
    assert out["sea_surface_temperature"].values[0, 0] == 290.0
    assert out["sea_surface_temperature"].attrs["units"] == "K"
    meta = json.loads(out.attrs["mdt_pairing"])
    assert meta["excluded"]["land_masked"] == 1


def test_ghrsst_time_mode_default_native():
    """GHRSST default product/time_mode are explicit and recorded."""
    spec = get_family("ghrsst")
    assert spec.default_kwargs["product"] == "ghrsst_ncei_avhrr_anl"
    assert spec.default_kwargs["time_mode"] == "native"


def test_ceres_local_gated_without_files():
    """ceres_local has no native reader; readiness gates until files given."""
    spec = get_family("ceres_local")
    assert spec.reader is None
    assert spec.access == "local_files"
    assert spec.probe({}).state == "gated"
    assert spec.probe({"files": "/data/ceres.nc"}).state == "ready"


def test_ghcnh_family_registered():
    """GHCNh (ISD successor) family: anonymous parquet reader, unit normalization."""
    import numpy as np
    import xarray as xr

    from mdt.families import apply_family_conventions

    spec = get_family("ghcnh")
    assert spec.reader == "ghcnh"
    assert spec.default_kwargs["layout"] == "parquet"
    assert spec.require_selection
    # Global runs select stations from a file rather than inline lists.
    assert "stations_file" in spec.selection_keys
    ds = xr.Dataset(
        {
            "temperature": ("time", [15.0]),
            "wind_speed": ("time", [4.0]),
            "wind_direction": ("time", [180.0]),
        },
        coords={"time": [0]},
    )
    ds["temperature"].attrs["units"] = "degC"
    ds["wind_speed"].attrs["units"] = "m/s"
    out = apply_family_conventions(ds, spec)
    np.testing.assert_allclose(out["temperature"].values, [288.15])
    np.testing.assert_allclose(out["v_wind"].values, [4.0], atol=1e-12)
    assert out["u_wind"].attrs["units"] == "m s-1"


def test_wind_components_meteorological_convention():
    """u=-ws*sin(dir), v=-ws*cos(dir); northerly wind (dir=0) → v<0, u=0."""
    import numpy as np
    import xarray as xr

    from mdt.families import _wind_components

    ds = xr.Dataset(
        {"ws": ("time", [10.0, 5.0]), "wdir": ("time", [0.0, 90.0])},
        coords={"time": [0, 1]},
    )
    ds["ws"].attrs["units"] = "m s-1"
    out = _wind_components(ds, "ws", "wdir")
    np.testing.assert_allclose(out["u_wind"].values, [0.0, -5.0], atol=1e-12)
    np.testing.assert_allclose(out["v_wind"].values, [-10.0, 0.0], atol=1e-12)


def test_apply_family_conventions_ish_units_and_winds():
    """ISH temps normalize degC→K with documented source units; winds derived."""
    import numpy as np
    import xarray as xr

    from mdt.families import apply_family_conventions

    ds = xr.Dataset(
        {
            "t2m": ("time", [25.0]),
            "dew_pt_temp": ("time", [15.0]),
            "ws": ("time", [4.0]),
            "wdir": ("time", [180.0]),
        },
        coords={"time": [0]},
    )
    out = apply_family_conventions(ds, get_family("ish"))
    np.testing.assert_allclose(out["t2m"].values, [298.15])
    np.testing.assert_allclose(out["dew_pt_temp"].values, [288.15])
    assert out["t2m"].attrs["units"] == "K"
    # Southerly wind (dir=180): v=+ws, u≈0
    np.testing.assert_allclose(out["v_wind"].values, [4.0], atol=1e-12)
    assert out["u_wind"].attrs["units"] == "m s-1"


def test_apply_family_conventions_respects_existing_units():
    """Reader-provided unit attrs are never overwritten by assumptions."""
    import numpy as np
    import xarray as xr

    from mdt.families import apply_family_conventions

    ds = xr.Dataset({"t2m": ("time", [300.0])}, coords={"time": [0]})
    ds["t2m"].attrs["units"] = "K"  # already canonical
    out = apply_family_conventions(ds, get_family("ish"))
    np.testing.assert_allclose(out["t2m"].values, [300.0])


def test_ndbc_router_historical_for_old_dates():
    """Requests older than the realtime window route to historical archives."""
    spec = get_family("ndbc")
    merged = spec.kwargs_router({"dates": ["2026-05-01"], "stations": ["44009"]}, {})
    assert merged["realtime"] is False


def test_ndbc_router_realtime_for_recent_dates():
    """Recent requests stay on realtime files."""
    import pandas as pd

    spec = get_family("ndbc")
    recent = (pd.Timestamp.now() - pd.Timedelta(days=5)).strftime("%Y-%m-%d")
    merged = spec.kwargs_router({"dates": [recent], "stations": ["44009"]}, {})
    assert merged["realtime"] is True


def test_ndbc_router_explicit_option_wins():
    """An explicit realtime option is never overridden by routing."""
    spec = get_family("ndbc")
    merged = spec.kwargs_router({"dates": ["2020-01-01"], "realtime": True}, {"realtime": True})
    assert merged["realtime"] is True


def test_translate_options_applies_router():
    """translate_options runs the family router with explicit-option awareness."""
    details = {"family": "ndbc", "options": {"stations": ["44009"], "dates": ["2026-05-01"]}}
    merged = translate_options(get_family("ndbc"), details)
    assert merged["realtime"] is False
    assert merged["stations"] == ["44009"]


def test_dag_injects_family_kwarg(tmp_path):
    """Declared families flow to load nodes as an MDT-only 'family' kwarg."""
    import textwrap

    from mdt.config import ConfigParser
    from mdt.dag import DAGBuilder

    path = tmp_path / "wf.yaml"
    path.write_text(
        textwrap.dedent("""
        data:
          buoys:
            type: ndbc
            family: ndbc
            options: {stations: ["44009"], dates: ["2026-05-01"]}
        """)
    )
    dag = DAGBuilder(ConfigParser(path)).build()
    kwargs = dag.nodes["load_buoys"]["kwargs"]
    assert kwargs["family"] == "ndbc"
    assert kwargs["realtime"] is False  # router applied


def test_load_data_applies_family_conventions(mocker):
    """Fresh retrievals get unit normalization; the family kwarg never reaches the reader."""
    import numpy as np
    import xarray as xr

    from mdt.tasks.data import load_data

    fake = xr.Dataset({"t2m": ("time", [20.0])}, coords={"time": [0]})
    fake_load = mocker.patch("monetio.load", return_value=fake)
    out = load_data("obs", "ish_lite", {"family": "ish", "box": [36, -80, 42, -72]})
    np.testing.assert_allclose(out["t2m"].values, [293.15])
    assert "family" not in fake_load.call_args.kwargs


def test_point_obs_uwind_vwind_no_model_wspd_derivation(mocker):
    """Point observations with u/v must NOT gain a model-named WSPD variable.

    Regression: auto-derivation used to fire on observation datasets too;
    the derived WSPD_10maboveground then collided with the real model field
    at pairing and wind stats compared observations against themselves
    (RMSE=0, R2=1). Derivation is gridded-model-only (y/x dims).
    """
    import xarray as xr

    from mdt.tasks.data import load_data

    fake = xr.Dataset(
        {"u_wind": ("time", [1.0]), "v_wind": ("time", [2.0])},
        coords={"time": [0]},
    )
    mocker.patch("monetio.load", return_value=fake)
    out = load_data("obs", "ghcnh", {})
    assert "WSPD_10maboveground" not in out


def test_gridded_model_uwind_vwind_derives_wspd(mocker):
    """Gridded model data (y/x dims) still gains the WSPD convenience field."""
    import numpy as np
    import xarray as xr

    from mdt.tasks.data import load_data

    fake = xr.Dataset(
        {"UGRD": (("y", "x"), [[3.0]]), "VGRD": (("y", "x"), [[4.0]])},
        coords={"y": [0.0], "x": [0.0]},
    )
    mocker.patch("monetio.load", return_value=fake)
    out = load_data("model", "gefs", {})
    np.testing.assert_allclose(out["WSPD_10maboveground"].values, [[5.0]])
