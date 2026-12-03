"""Canonical-unit normalization between model and observation sources.

Feature 002 FR-009 (research R7): a small explicit conversion table rather
than a general units library. Unknown conversions fail with an error naming
the variable and both units; equivalences are directly testable (SC-006).

PM2.5 scope (user directive): particulate mass concentrations stay in
µg m-3 on both sides; gas conversions are added with their story.
"""

from __future__ import annotations

import logging

import xarray as xr

logger = logging.getLogger(__name__)

# Unit-string aliases → canonical spelling. Reader libraries emit several
# Unicode/ASCII spellings of the same unit.
_ALIASES = {
    "k": "K",
    "kelvin": "K",
    "degc": "degC",
    "c": "degC",
    "celsius": "degC",
    "degrees_c": "degC",
    "deg_c": "degC",
    "pa": "Pa",
    "hpa": "hPa",
    "mb": "hPa",
    "mbar": "hPa",
    "m/s": "m s-1",
    "m s-1": "m s-1",
    "ms-1": "m s-1",
    "µg m-3": "µg m-3",
    "ug m-3": "µg m-3",
    "µg/m³": "µg m-3",
    "ug/m3": "µg m-3",
    "ugm-3": "µg m-3",
    "µgm-3": "µg m-3",
    "ugm3": "µg m-3",
    "µg/m3": "µg m-3",
    "kg m-3": "kg m-3",
    "kg/m3": "kg m-3",
    "kgm-3": "kg m-3",
    "w m-2": "W m-2",
    "w/m2": "W m-2",
    "w/m^2": "W m-2",
    "wm-2": "W m-2",
    "j m-2": "J m-2",
    "j/m2": "J m-2",
    "jm-2": "J m-2",
    "degrees": "degrees",
    "degree": "degrees",
    "%": "%",
    "1": "1",
    "dimensionless": "1",
}


class UnitMismatchError(ValueError):
    """No known conversion between two units for a variable (FR-009)."""

    def __init__(self, variable: str, from_unit: str, to_unit: str):
        """Record the variable and both unit spellings in the message."""
        self.variable = variable
        self.from_unit = from_unit
        self.to_unit = to_unit
        super().__init__(f"Variable '{variable}': no known conversion from '{from_unit}' to '{to_unit}'.")


def canonical_unit(unit: str) -> str:
    """Normalize a unit string to its canonical spelling."""
    text = str(unit).strip()
    return _ALIASES.get(text.lower(), text)


def _conversion(from_unit: str, to_unit: str) -> tuple[float, float] | None:
    """Return (factor, offset) with ``value_to = value_from * factor + offset``."""
    table = {
        ("degC", "K"): (1.0, 273.15),
        ("K", "degC"): (1.0, -273.15),
        ("hPa", "Pa"): (100.0, 0.0),
        ("Pa", "hPa"): (0.01, 0.0),
        ("kg m-3", "µg m-3"): (1.0e9, 0.0),
        ("µg m-3", "kg m-3"): (1.0e-9, 0.0),
    }
    return table.get((from_unit, to_unit))


def normalize(da: xr.DataArray, target_unit: str, variable: str | None = None) -> xr.DataArray:
    """Convert a DataArray to ``target_unit`` using the canonical table.

    The source unit is read from ``da.attrs['units']``; a missing unit is an
    error (never assume). Identical canonical units pass through unchanged
    with the canonical spelling recorded. Unknown pairs raise
    :class:`UnitMismatchError` naming the variable and both units.
    """
    name = variable or str(da.name or "value")
    source = da.attrs.get("units")
    if source is None:
        raise UnitMismatchError(name, "<missing>", target_unit)
    src = canonical_unit(source)
    dst = canonical_unit(target_unit)
    if src == dst:
        out = da.copy()
        out.attrs["units"] = dst
        return out
    conv = _conversion(src, dst)
    if conv is None:
        raise UnitMismatchError(name, str(source), target_unit)
    factor, offset = conv
    out = da * factor + offset
    out.attrs = dict(da.attrs)
    out.attrs["units"] = dst
    out.attrs.setdefault("history", "")
    out.attrs["history"] = (out.attrs["history"] + f" [mdt] normalized {source} -> {dst}.").strip()
    logger.debug("Normalized '%s' from %s to %s.", name, src, dst)
    return out


def accumulation_to_flux(da: xr.DataArray, window_seconds: float, variable: str | None = None) -> xr.DataArray:
    """Convert an accumulated energy density (J m-2) to a mean flux (W m-2).

    FR-023: model radiation may be published as a time-integrated accumulation
    over an averaging window while station radiometers report instantaneous
    W m-2. Divide the accumulation by the window length to obtain the mean
    flux over that window, and record the window in provenance so the
    averaging basis is explicit (never a silent rate/accumulation mismatch).

    A field already in W m-2 passes through unchanged (its window is recorded
    if provided). ``window_seconds`` must be positive.
    """
    name = variable or str(da.name or "flux")
    if window_seconds <= 0:
        raise ValueError(f"Variable '{name}': accumulation window must be positive, got {window_seconds}.")
    unit = canonical_unit(da.attrs.get("units", ""))
    out = da.copy()
    out.attrs = dict(da.attrs)
    if unit == "J m-2":
        out = da / float(window_seconds)
        out.attrs = dict(da.attrs)
        out.attrs["units"] = "W m-2"
        out.attrs["averaging_window_seconds"] = float(window_seconds)
        out.attrs.setdefault("history", "")
        out.attrs["history"] = (out.attrs["history"] + f" [mdt] {name}: J m-2 / {window_seconds}s -> W m-2.").strip()
        logger.debug("Converted accumulation '%s' to flux over %ss window.", name, window_seconds)
    elif unit == "W m-2":
        out.attrs["averaging_window_seconds"] = float(window_seconds)
    else:
        raise UnitMismatchError(name, str(da.attrs.get("units")), "W m-2 (from J m-2 accumulation)")
    return out
