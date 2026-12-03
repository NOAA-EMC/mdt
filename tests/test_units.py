"""Canonical-unit normalization tests (feature 002 FR-009, SC-006)."""

import numpy as np
import pytest
import xarray as xr

from mdt.units import UnitMismatchError, canonical_unit, normalize


def _da(values, units, name="pm25"):
    """Build a 1-D DataArray with unit attrs."""
    return xr.DataArray(np.asarray(values, dtype=float), dims="time", name=name, attrs={"units": units})


def test_unit_aliases_collapse():
    """Reader spelling variants map to one canonical unit."""
    assert canonical_unit("µg/m³") == canonical_unit("ug/m3") == "µg m-3"
    assert canonical_unit("degC") == canonical_unit("celsius")


def test_identity_passthrough():
    """Same canonical unit passes through with canonical spelling."""
    da = _da([1.0, 2.0], "ug/m3")
    out = normalize(da, "µg m-3")
    np.testing.assert_array_equal(out.values, da.values)
    assert out.attrs["units"] == "µg m-3"


def test_temperature_equivalence():
    """DegC and K expressions of the same field normalize identically (SC-006)."""
    c = normalize(_da([0.0, 25.0], "degC", "temperature"), "K")
    k = normalize(_da([273.15, 298.15], "K", "temperature"), "K")
    np.testing.assert_allclose(c.values, k.values)


def test_pressure_equivalence():
    """HPa → Pa conversion is exact."""
    out = normalize(_da([1013.25], "hPa", "pressure"), "Pa")
    np.testing.assert_allclose(out.values, [101325.0])


def test_pm25_mass_concentration_equivalence():
    """Kg m-3 and µg m-3 expressions normalize identically (SC-011 scope: PM)."""
    kg = normalize(_da([3.9e-8], "kg m-3"), "µg m-3")
    ug = normalize(_da([39.0], "ug/m3"), "µg m-3")
    np.testing.assert_allclose(kg.values, ug.values)


def test_unknown_conversion_names_variable_and_units():
    """FR-009: no silent coercion — error names variable and both units."""
    with pytest.raises(UnitMismatchError) as exc:
        normalize(_da([1.0], "ppm"), "µg m-3", variable="pm25")
    assert "pm25" in str(exc.value)
    assert "ppm" in str(exc.value)
    assert "µg m-3" in str(exc.value)


def test_missing_units_rejected():
    """A variable without unit attrs must not be assumed."""
    da = xr.DataArray([1.0], dims="time", name="mystery")
    with pytest.raises(UnitMismatchError, match="missing"):
        normalize(da, "K")


def test_radiation_flux_identity():
    """W m-2 spelling variants normalize to canonical W m-2 unchanged."""
    da = _da([200.0, 300.0], "W/m2", "ghi")
    out = normalize(da, "W m-2")
    np.testing.assert_array_equal(out.values, da.values)
    assert out.attrs["units"] == "W m-2"


def test_accumulation_to_flux_divides_window():
    """J m-2 accumulation over a window becomes mean W m-2 flux (FR-023)."""
    from mdt.units import accumulation_to_flux

    # 3-hour accumulation of 100 W/m² mean → 1.08e6 J/m²; recover 100 W/m².
    da = _da([1.08e6], "J m-2", "dswrf")
    out = accumulation_to_flux(da, 3 * 3600.0)
    np.testing.assert_allclose(out.values, [100.0])
    assert out.attrs["units"] == "W m-2"
    assert out.attrs["averaging_window_seconds"] == 10800.0


def test_accumulation_to_flux_passthrough_records_window():
    """An already-flux field passes through with its window recorded."""
    from mdt.units import accumulation_to_flux

    da = _da([100.0], "W m-2", "dswrf")
    out = accumulation_to_flux(da, 3600.0)
    np.testing.assert_array_equal(out.values, [100.0])
    assert out.attrs["averaging_window_seconds"] == 3600.0


def test_accumulation_to_flux_rejects_nonpositive_window():
    """A zero/negative window is a clear error, not a divide-by-zero."""
    from mdt.units import accumulation_to_flux

    with pytest.raises(ValueError, match="positive"):
        accumulation_to_flux(_da([1.0], "J m-2"), 0.0)
