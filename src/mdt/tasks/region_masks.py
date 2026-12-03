"""Thin bridge to MONET's region-mask API (separation of concerns).

Region *definitions* — which regions exist, their polygons, and the raster
labelled mask — are owned by MONET (``monet.util.mask``). MDT only asks for
them; it never hardcodes region names or ships mask data.

Config surface (both optional, in any statistics/plots task):

``region_mask``
    MONET mask name, e.g. ``ipcc_ar6``, ``giorgi``, ``ncep``, ``land``.
``regions``
    Region subset; ``all`` (or omitted) means every region the mask defines.
    A plain list still works and is validated against the mask.

Usage::

    kwargs = apply_region_options(kwargs)   # expands region_mask -> regions
"""

from __future__ import annotations

import logging
from typing import Any, Dict

logger = logging.getLogger(__name__)


def resolve_region_options(kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize ``region_mask``/``regions`` options for statistics or plots.

    When ``region_mask`` is present it is added to the pairing mask chain and
    ``regions`` is expanded through MONET's mask definitions (``"all"`` →
    every region). MDT therefore never needs a hardcoded region list.

    Parameters
    ----------
    kwargs : dict
        Task kwargs, mutated copy returned. Recognized keys: ``region_mask``
        (MONET mask name) and ``regions`` (list, ``"all"``, or None).

    Returns
    -------
    dict
        The kwargs with ``regions`` expanded and ``region_mask`` removed (it
        belongs at pairing time, not statistics time).
    """
    kwargs = dict(kwargs)
    mask_name = kwargs.pop("region_mask", None)
    regions = kwargs.get("regions")
    if mask_name is None:
        return kwargs
    from monet.util.mask import resolve_regions

    kwargs["regions"] = resolve_regions(mask_name, regions)
    kwargs["region_mask_name"] = mask_name
    logger.info(
        "Resolved %d region(s) from MONET mask '%s'.",
        len(kwargs["regions"]),
        mask_name,
    )
    return kwargs
