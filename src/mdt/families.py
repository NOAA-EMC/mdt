"""Observation/reference family registry (feature 002-gcafs-met-evaluation).

A *family* bundles the reader defaults, access mode, pairing kind, variable
aliases, canonical units, and readiness probe for one observation or
reference product. The registry is declarative: config validation, the prep
readiness report, and the load path all consult it instead of hard-coding
per-product behavior.

Data model: specs/002-gcafs-met-evaluation/data-model.md §1-2.
"""

from __future__ import annotations

import os
import pathlib
from dataclasses import dataclass, field
from typing import Any, Callable

ACCESS_MODES = ("anonymous", "earthdata", "local_files")
PAIRING_KINDS = ("point", "gridded", "trajectory", "profile", "swath")


@dataclass(frozen=True)
class Readiness:
    """Per-family access-readiness result (data-model.md §2).

    ``state`` is ``ready`` or ``gated``; a gated family carries an actionable
    ``hint`` describing how to satisfy the prerequisite. State only changes
    when the environment changes (credential file appears, files provided) —
    never by retry.
    """

    family: str
    state: str
    reason: str
    hint: str | None = None

    def __post_init__(self) -> None:
        """Validate the state enum."""
        if self.state not in ("ready", "gated"):
            raise ValueError(f"Readiness.state must be 'ready' or 'gated', got {self.state!r}.")


@dataclass(frozen=True)
class FamilySpec:
    """Declarative registry entry for one observation/reference family.

    Fields follow data-model.md §1. ``selection_keys`` lists config/reader
    kwargs that bound the retrieval (sites/country/provider/...); families
    with ``require_selection`` must receive at least one of them.
    """

    name: str
    reader: str | None
    access: str
    pairing_kind: str
    default_kwargs: dict[str, Any] = field(default_factory=dict)
    required_options: tuple[str, ...] = ()
    variable_aliases: dict[str, str] = field(default_factory=dict)
    canonical_units: dict[str, str] = field(default_factory=dict)
    readiness_probe: Callable[[dict[str, Any]], Readiness] | None = None
    provisioning_hint: str | None = None
    selection_keys: tuple[str, ...] = ()
    require_selection: bool = False
    # Documented source-unit assumptions applied when the reader omits unit
    # attrs (data-model.md §1 extension, research R7/R8). Never guessed at
    # runtime: every entry is a verified archive convention.
    source_units: dict[str, str] = field(default_factory=dict)
    # Optional family-specific derivation (e.g. ISH wind speed/direction →
    # components). Pure function: Dataset in → Dataset out.
    post_transform: Callable[[Any], Any] | None = None
    # Optional period/source routing applied to merged reader kwargs
    # (e.g. NDBC realtime vs historical). Explicit user options always win.
    kwargs_router: Callable[[dict[str, Any], dict[str, Any]], dict[str, Any]] | None = None

    def __post_init__(self) -> None:
        """Validate enum fields and unit-table completeness."""
        if self.access not in ACCESS_MODES:
            raise ValueError(f"FamilySpec.access must be one of {ACCESS_MODES}, got {self.access!r}.")
        if self.pairing_kind not in PAIRING_KINDS:
            raise ValueError(f"FamilySpec.pairing_kind must be one of {PAIRING_KINDS}, got {self.pairing_kind!r}.")
        missing = set(self.variable_aliases.values()) - set(self.canonical_units)
        if missing:
            raise ValueError(f"Family '{self.name}': canonical_units missing entries for {sorted(missing)}.")

    def probe(self, options: dict[str, Any]) -> Readiness:
        """Evaluate access readiness without network I/O."""
        if self.readiness_probe is not None:
            return self.readiness_probe(options)
        return Readiness(self.name, "ready", f"{self.access} access")


def earthdata_netrc_ready() -> bool:
    """Whether ~/.netrc carries credentials for urs.earthdata.nasa.gov.

    Uses the stdlib netrc parser; a malformed or unreadable file counts as
    not ready (the readiness report must never crash on bad credentials).
    """
    path = pathlib.Path(os.environ.get("NETRC", str(pathlib.Path.home() / ".netrc")))
    if not path.is_file():
        return False
    try:
        import netrc

        return netrc.netrc(str(path)).authenticators("urs.earthdata.nasa.gov") is not None
    except Exception:
        return False


def _earthdata_probe(name: str, hint: str, allow_userpass: bool = False) -> Callable[[dict[str, Any]], Readiness]:
    """Build an Earthdata readiness probe for a credentialed family."""

    def probe(options: dict[str, Any]) -> Readiness:
        if earthdata_netrc_ready():
            return Readiness(name, "ready", "Earthdata credentials in ~/.netrc")
        if allow_userpass and options.get("username") and options.get("password"):
            return Readiness(name, "ready", "Earthdata username/password options provided")
        return Readiness(name, "gated", "Earthdata credentials missing", hint)

    return probe


def _local_files_probe(name: str, hint: str) -> Callable[[dict[str, Any]], Readiness]:
    """Build a local-provisioning readiness probe (files must be configured)."""

    def probe(options: dict[str, Any]) -> Readiness:
        if options.get("files"):
            return Readiness(name, "ready", "local files provided")
        return Readiness(name, "gated", "local files required", hint)

    return probe


EARTHDATA_HINT = (
    "Create ~/.netrc with: machine urs.earthdata.nasa.gov login <user> password <pass> "
    "(chmod 600). Register at https://urs.earthdata.nasa.gov and authorize GES DISC access."
)

_REGISTRY: dict[str, FamilySpec] = {}


def register_family(spec: FamilySpec) -> None:
    """Register a family; names must be unique (data-model.md §1)."""
    if spec.name in _REGISTRY:
        raise ValueError(f"Family '{spec.name}' is already registered.")
    _REGISTRY[spec.name] = spec


def get_family(name: str) -> FamilySpec:
    """Resolve a family by name, listing known families on failure."""
    try:
        return _REGISTRY[name]
    except KeyError:
        raise ValueError(f"Unknown family '{name}'. Known families: {', '.join(sorted(_REGISTRY))}.") from None


def known_families() -> list[str]:
    """Sorted registered family names."""
    return sorted(_REGISTRY)


def family_for_dataset(details: dict[str, Any]) -> FamilySpec | None:
    """Resolve the family for a dataset config block, if declared."""
    name = details.get("family")
    if name is None:
        return None
    return get_family(str(name))


def translate_options(spec: FamilySpec, details: dict[str, Any]) -> dict[str, Any]:
    """Merge family defaults with dataset options into reader kwargs.

    Precedence: explicit ``kwargs`` > ``options`` > family defaults.
    ``options`` is the feature-002 spelling; ``kwargs`` remains supported for
    compatibility with existing configs.
    """
    merged: dict[str, Any] = dict(spec.default_kwargs)
    merged.update(details.get("options") or {})
    merged.update(details.get("kwargs") or {})
    if spec.kwargs_router is not None:
        explicit = {**(details.get("options") or {}), **(details.get("kwargs") or {})}
        merged = spec.kwargs_router(merged, explicit)
    return merged


def _ndbc_period_router(merged: dict[str, Any], explicit: dict[str, Any]) -> dict[str, Any]:
    """Route NDBC requests between realtime (~45-day) and historical archives.

    Research R8: realtime2 files hold roughly the last 45 days; older periods
    must use historical per-station-year files. An explicit ``realtime``
    option always wins; otherwise the newest requested date decides.
    """
    import pandas as pd

    if "realtime" in explicit or "files" in merged:
        return merged
    dates = merged.get("dates")
    years = merged.get("years")
    if dates is None and years is not None:
        merged["realtime"] = False
        return merged
    if dates is None:
        return merged
    try:
        newest = pd.DatetimeIndex(pd.to_datetime(dates)).max()
    except (TypeError, ValueError):
        return merged
    merged["realtime"] = bool(newest >= pd.Timestamp.now().normalize() - pd.Timedelta(days=45))
    return merged


# -- registered families ------------------------------------------------------
# Scope note (user directive 2026-11-24): this implementation slice covers
# OpenAQ PM2.5 only; remaining families from the spec are registered as their
# tasks land. Entries below follow contracts/config.md §2.

register_family(
    FamilySpec(
        name="openaq",
        reader="openaq_aws",
        access="anonymous",
        pairing_kind="point",
        default_kwargs={"wide_fmt": True, "as_xarray": True},
        selection_keys=("siteid", "country", "provider"),
        require_selection=True,
        # Keep the reader's variable name (pm25_ugm3): existing prepared
        # stores and example configs reference it; renaming would break
        # cache reads (FR-012 additive guarantee).
        variable_aliases={},
        canonical_units={"pm25_ugm3": "µg m-3"},
        provisioning_hint="Provide at least one of siteid/country/provider (explicit siteid lists are fastest).",
    )
)


def _wind_components(ds: Any, speed: str, direction: str) -> Any:
    """Attach u/v wind components using monet's ``wsdir2uv`` conversion.

    The meteorological speed/direction -> u/v math lives upstream in
    ``monet.util.tools.wsdir2uv`` (backend-agnostic, dask-aware); MDT only
    selects the source variables and names the results. Existing components
    are never overwritten.
    """
    from monet.util.tools import wsdir2uv

    if speed not in ds or direction not in ds or ("u_wind" in ds and "v_wind" in ds):
        return ds
    u, v = wsdir2uv(ds[speed], ds[direction])
    units = ds[speed].attrs.get("units", "m s-1")
    u.attrs = {"units": units, "standard_name": "eastward_wind"}
    v.attrs = {"units": units, "standard_name": "northward_wind"}
    return ds.assign(u_wind=u, v_wind=v)


register_family(
    FamilySpec(
        name="ish",
        reader="ish_lite",
        access="anonymous",
        pairing_kind="point",
        default_kwargs={"tolerate": "input"},
        # box order is [latmin, lonmin, latmax, lonmax] (verified ish.py).
        selection_keys=("box", "country", "state", "site"),
        require_selection=True,
        variable_aliases={},
        # ISH-lite conventions (NOAA ISD-lite format, scaled /10 by reader):
        # temperatures degC, sea-level pressure hPa, wind speed m/s.
        source_units={"t2m": "degC", "dew_pt_temp": "degC", "press": "hPa", "ws": "m s-1"},
        canonical_units={"t2m": "K", "dew_pt_temp": "K", "press": "Pa", "ws": "m s-1", "u_wind": "m s-1", "v_wind": "m s-1"},
        post_transform=lambda ds: _wind_components(ds, "ws", "wdir"),
        provisioning_hint=(
            "Provide box/country/state/site selection. Note: the ISD archive (AWS and NCEI) "
            "currently ends in 2025; requests beyond coverage fail with 'No data URLs found'."
        ),
    )
)

register_family(
    FamilySpec(
        name="ndbc",
        reader="ndbc",
        access="anonymous",
        pairing_kind="point",
        # tolerate='input' (monetio v1): a dead/seasonal station skips with
        # recorded provenance instead of failing the whole network (FR-014).
        default_kwargs={"as_xarray": True, "tolerate": "input"},
        selection_keys=("stations",),
        require_selection=True,
        variable_aliases={},
        # NDBC stdmet conventions: temperatures degC, pressure hPa, wind m/s.
        source_units={
            "air_temperature": "degC",
            "dew_point_temperature": "degC",
            "sea_surface_temperature": "degC",
            "air_pressure": "hPa",
            "wind_speed": "m s-1",
        },
        canonical_units={
            "air_temperature": "K",
            "dew_point_temperature": "K",
            "sea_surface_temperature": "K",
            "air_pressure": "Pa",
            "wind_speed": "m s-1",
            "u_wind": "m s-1",
            "v_wind": "m s-1",
        },
        post_transform=lambda ds: _wind_components(ds, "wind_speed", "wind_direction"),
        kwargs_router=_ndbc_period_router,
        provisioning_hint="Provide buoy station IDs. Realtime files cover ~45 days; older periods use historical archives (published per year).",
    )
)


def _radiation_qc(ds: Any, pairs: tuple[tuple[str, str], ...]) -> Any:
    """Mask radiation values whose GML QC flag is non-zero; count exclusions.

    SURFRAD/SOLRAD publish ``{value}_flag`` columns (0 = good). Flagged
    values become NaN and the per-variable excluded counts are recorded in
    ``attrs['mdt_qc']`` (JSON) so gaps are never silent (FR-023).
    """
    import json

    counts: dict[str, int] = {}
    for var, flag in pairs:
        if var in ds and flag in ds:
            bad = ds[flag].fillna(0) != 0
            n = int(bad.sum())
            if n:
                ds[var] = ds[var].where(~bad)
            counts[var] = n
    if counts:
        ds.attrs["mdt_qc"] = json.dumps({"excluded_by_flag": counts})
    return ds


_SURFRAD_QC_PAIRS = (
    ("ghi", "dw_solar_flag"),
    ("dni", "direct_n_flag"),
    ("dhi", "diffuse_flag"),
    ("dw_ir", "dw_ir_flag"),
    ("uw_ir", "uw_ir_flag"),
)
_SOLRAD_QC_PAIRS = (
    ("ghi", "ghi_flag"),
    ("dni", "dni_flag"),
    ("dhi", "dhi_flag"),
    ("dpir", "dpir_flag"),
)

register_family(
    FamilySpec(
        name="surfrad",
        reader="surfrad",
        access="anonymous",
        pairing_kind="point",
        default_kwargs={"tolerate": "input"},
        required_options=("sites",),
        selection_keys=("sites",),
        variable_aliases={},
        # GML SURFRAD fluxes are instantaneous W/m² (1-min or 3-min samples).
        source_units={"ghi": "W m-2", "dni": "W m-2", "dhi": "W m-2", "dw_ir": "W m-2", "uw_ir": "W m-2"},
        canonical_units={"ghi": "W m-2", "dni": "W m-2", "dhi": "W m-2", "dw_ir": "W m-2", "uw_ir": "W m-2"},
        post_transform=lambda ds: _radiation_qc(ds, _SURFRAD_QC_PAIRS),
        provisioning_hint="sites ⊆ {tbl,bon,fpk,gwn,psu,sxf,dra}; dates AND sites are both required by the reader.",
    )
)

register_family(
    FamilySpec(
        name="solrad",
        reader="solrad",
        access="anonymous",
        pairing_kind="point",
        default_kwargs={"tolerate": "input"},
        required_options=("sites",),
        selection_keys=("sites",),
        variable_aliases={},
        source_units={"ghi": "W m-2", "dni": "W m-2", "dhi": "W m-2", "dpir": "W m-2"},
        canonical_units={"ghi": "W m-2", "dni": "W m-2", "dhi": "W m-2", "dpir": "W m-2"},
        post_transform=lambda ds: _radiation_qc(ds, _SOLRAD_QC_PAIRS),
        provisioning_hint="sites ⊆ {abq,bis,hnx,msn,slc,sea,ste}; dates AND sites are both required by the reader.",
    )
)


def _ghrsst_ocean_mask(ds: Any) -> Any:
    """Restrict GHRSST SST to open-ocean points; count excluded land cells.

    FR-026: the comparison is ocean-only. The L4 ``mask`` field is a bitfield
    (flag_masks [1,2,4,8,16]); bit 0 (value 1) is water. Cells whose mask is
    not open water are set to NaN and the count recorded in
    ``attrs['mdt_pairing']`` (land_masked) so the exclusion is never silent.
    """
    import json

    sst = "sea_surface_temperature" if "sea_surface_temperature" in ds else "analysed_sst"
    if sst not in ds or "mask" not in ds:
        return ds
    ocean = ds["mask"] == 1
    n_land = int((~ocean).sum())
    ds[sst] = ds[sst].where(ocean)
    ds.attrs["mdt_pairing"] = json.dumps({"excluded": {"land_masked": n_land}, "policies": {"ocean_only": True}})
    return ds


register_family(
    FamilySpec(
        name="ghrsst",
        reader="ghrsst",
        access="anonymous",
        pairing_kind="gridded",
        # NCEI daily L4 analyses (anonymous HTTPS; NOT PO.DAAC). time_mode is
        # an explicit, recorded choice: 'emc' shifts analysis time +24h
        # (AVHRR OI) / +12h (Geo-Polar) — wrong convention shifts a day.
        default_kwargs={"product": "ghrsst_ncei_avhrr_anl", "time_mode": "native"},
        variable_aliases={"analysed_sst": "sea_surface_temperature"},
        canonical_units={"sea_surface_temperature": "K"},
        post_transform=_ghrsst_ocean_mask,
        provisioning_hint="product ∈ {ghrsst_ncei_avhrr_anl, ghrsst_ospo_geopolar_anl}; daily L4, ocean-only.",
    )
)

register_family(
    FamilySpec(
        name="ghcnh",
        reader="ghcnh",
        access="anonymous",
        pairing_kind="point",
        default_kwargs={"tolerate": "input", "layout": "parquet"},
        # box order: [latmin, lonmin, latmax, lonmax] (matches ISH readers).
        selection_keys=("box", "country", "state", "siteid", "stations_file"),
        require_selection=True,
        variable_aliases={},
        # Reader sets physical-unit attrs (degC/hPa/m/s per GHCNh docs).
        canonical_units={
            "temperature": "K",
            "dew_point_temperature": "K",
            "sea_level_pressure": "Pa",
            "station_level_pressure": "Pa",
            "u_wind": "m s-1",
            "v_wind": "m s-1",
        },
        post_transform=lambda ds: _wind_components(ds, "wind_speed", "wind_direction"),
        provisioning_hint=(
            "Provide box/country/state/siteid selection. GHCNh (ISD successor) updates daily "
            "with a few days' lag; per-year parquet files are published per station."
        ),
    )
)

register_family(
    FamilySpec(
        name="era5",
        reader="era5",
        access="anonymous",
        pairing_kind="gridded",
        # Anonymous public archives (research R2, live-verified): AWS Icechunk
        # default, Google ARCO fallback. The reader's `source` kwarg forwards
        # through monetio.load (positional-only loader fix, R3).
        default_kwargs={"source": "aws", "include_era5t": False},
        required_options=("variables",),
        variable_aliases={},
        canonical_units={},  # ERA5 public archives already emit K / Pa / m/s
        provisioning_hint=(
            "Public archives need no credentials. Final (non-ERA5T) data ends ~2026-06-30; "
            "set include_era5t: true for the preliminary tail. gcsfs (arco) / pcodec (aws) required."
        ),
    )
)


# CERES-class radiation: monetio has NO native CERES reader (verified against
# SOURCE_MANIFEST). FR-024 supports (a) user-provided gridded files through
# MDT's generic gridded ingestion, or (b) an explicitly labeled reanalysis
# radiation substitute (a merra2 dataset with rad/flx product).
CERES_GAP_MESSAGE = (
    "monetio has no native CERES reader. Provide either 'files' (user-downloaded gridded "
    "CERES NetCDF, e.g. SYN1deg — requires your Earthdata access) or 'substitute: <dataset>' "
    "referencing a merra2 radiation-product dataset (labeled as a substitute in all outputs)."
)

register_family(
    FamilySpec(
        name="ceres_local",
        reader=None,  # generic gridded ingestion in mdt.tasks.data
        access="local_files",
        pairing_kind="gridded",
        required_options=("files",),
        readiness_probe=_local_files_probe("ceres_local", CERES_GAP_MESSAGE),
        provisioning_hint=CERES_GAP_MESSAGE,
    )
)


def apply_family_conventions(ds: Any, spec: FamilySpec) -> Any:
    """Apply alias renames, documented source units, derivations, normalization.

    Order (research R7): rename aliases → fill missing unit attrs from
    ``source_units`` (documented archive conventions, never guesses) →
    family derivations (e.g. wind components) → normalize each variable with
    a canonical-unit entry to that unit. Variables without unit information
    are left untouched with a debug note (FR-014: no silent coercion).
    """
    import logging

    import xarray as xr

    from mdt.units import UnitMismatchError, normalize

    logger = logging.getLogger(__name__)
    if not isinstance(ds, xr.Dataset):
        return ds
    renames = {k: v for k, v in spec.variable_aliases.items() if k in ds and v not in ds}
    if renames:
        ds = ds.rename(renames)
    for var, unit in spec.source_units.items():
        if var in ds and "units" not in ds[var].attrs:
            ds[var].attrs["units"] = unit
    if spec.post_transform is not None:
        ds = spec.post_transform(ds)
    for var, target in spec.canonical_units.items():
        if var not in ds:
            continue
        if "units" not in ds[var].attrs:
            logger.debug("Family '%s': variable '%s' has no unit information; left unnormalized.", spec.name, var)
            continue
        try:
            ds[var] = normalize(ds[var], target, variable=var)
        except UnitMismatchError:
            logger.warning("Family '%s': cannot normalize '%s' to '%s'; left in source units.", spec.name, var, target)
    return ds
