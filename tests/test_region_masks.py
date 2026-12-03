"""Region-mask bridge tests: MONET owns definitions, MDT only resolves names."""

from typing import ClassVar

import numpy as np
import pytest
import xarray as xr

from mdt.tasks.region_masks import resolve_region_options


def test_regions_all_expands_via_monet():
    """``regions: all`` expands to every region MONET's mask defines."""
    from monet.util.mask import list_regions

    out = resolve_region_options({"region_mask": "ipcc_ar6", "regions": "all"})
    expected = list_regions("ipcc_ar6")
    assert out["regions"] == expected
    assert "region_mask" not in out  # pairing-time concern, not stats
    assert out["region_mask_name"] == "ipcc_ar6"
    assert len(expected) == 58  # AR6 WGI v4 reference regions


def test_regions_none_means_all():
    """Omitting ``regions`` with a mask requests all of them."""
    out = resolve_region_options({"region_mask": "ipcc_ar6"})
    assert len(out["regions"]) == 58


def test_regions_subset_validated_by_monet():
    """A requested subset is validated against MONET's mask definitions."""
    out = resolve_region_options({"region_mask": "ipcc_ar6", "regions": ["WNA", "ENA"]})
    assert out["regions"] == ["ENA", "WNA"]


def test_unknown_region_names_the_mask_error():
    """An unknown region fails with MONET's message listing available names."""
    with pytest.raises(KeyError, match="no region"):
        resolve_region_options({"region_mask": "ipcc_ar6", "regions": ["NOT_A_REGION"]})


def test_no_mask_passes_kwargs_through():
    """Without ``region_mask`` nothing is rewritten (explicit lists still work)."""
    out = resolve_region_options({"regions": ["custom_a"], "obs_var": "x"})
    assert out == {"regions": ["custom_a"], "obs_var": "x"}


def test_statistics_accepts_region_mask(monkeypatch):
    """compute_statistics resolves ``region_mask`` instead of a hardcoded set."""
    from mdt.tasks import statistics

    captured = {}

    def fake_compute_single(name, metrics, data, kwargs):
        captured[name] = kwargs
        return {"mb": xr.DataArray(0.0)}

    monkeypatch.setattr(statistics, "_compute_single", fake_compute_single)
    ds = xr.Dataset(
        {"obs": ("x", [1.0]), "mod": ("x", [2.0]), "region": ("x", ["WNA"])},
        coords={"x": [0]},
    )
    statistics.compute_statistics(
        "s",
        ["mb"],
        ds,
        {
            "obs_var": "obs",
            "mod_var": "mod",
            "region_mask": "ipcc_ar6",
            "regions": ["WNA"],
            "savename": "stats_{region}.md",
            # Force the classic per-region path; the default ("auto") would
            # use the grouped backend, which does not call _compute_single.
            "stats_backend": "per_region",
        },
    )
    # The resolved subset reached the per-region computation.
    assert any("WNA" in kwargs.get("savename", "") for kwargs in captured.values())


def test_region_mask_name_does_not_reach_plot_constructor(mocker):
    """``region_mask_name`` must not be forwarded to the plot backend.

    Regression: matplotlib raised
    ``PathCollection.set() got an unexpected keyword argument 'region_mask_name'``.
    """

    class Dummy:
        instances: ClassVar[list] = []

        def __init__(self, data, **kwargs):
            self.kwargs = kwargs
            Dummy.instances.append(self)

        def plot(self, **kwargs):
            return None

        def save(self, *a, **k):
            return None

        def close(self):
            return None

    from mdt.tasks.plotting import generate_plot

    mocker.patch("mdt.tasks.plotting._find_plot_class", return_value=Dummy)
    ds = xr.Dataset(
        {"obs": ("x", [1.0, 2.0]), "mod": ("x", [1.5, 2.5]), "region": ("x", ["WNA", "ENA"])},
        coords={"x": [0, 1]},
    )
    generate_plot("r", "scatter", ds, {"var1": "obs", "var2": "mod", "region_mask": "ipcc_ar6", "regions": ["WNA"], "savename": "r_{region}.png"})
    # An explicit subset must NOT expand to the whole mask.
    assert len(Dummy.instances) == 1
    for inst in Dummy.instances:
        assert "region_mask_name" not in inst.kwargs


def test_mdt_only_keys_do_not_reach_metrics():
    """``region_mask_name``/``regions`` must not be forwarded to monet-stats.

    Regression: MB() received ``region_mask_name`` and raised TypeError.
    """
    from mdt.tasks.statistics import compute_statistics

    ds = xr.Dataset(
        {"obs": ("x", [1.0, 2.0, 3.0]), "mod": ("x", [2.0, 3.0, 4.0])},
        coords={"x": [0, 1, 2]},
    )
    out = compute_statistics("s", ["mb"], ds, {"obs_var": "obs", "mod_var": "mod"})
    assert abs(float(out["mb"].mean()) - 1.0) < 1e-6


def test_masks_are_vendored_no_network(monkeypatch):
    """AR6 mask resolves from packaged data; no download is attempted."""
    import monet.util.mask as mask_mod

    def fail_download(*a, **k):
        raise AssertionError("network download must not be attempted for a vendored mask")

    monkeypatch.setattr(mask_mod.RegionDefinitions, "download_ipcc_ar6", staticmethod(fail_download))
    assert len(mask_mod.list_regions("ipcc_ar6")) == 58


def test_region_ids_roundtrip():
    """EarthMask.region_ids maps names back to raster ids."""
    from monet.util.mask import get_mask

    mask = get_mask("ipcc_ar6")
    ids = mask.region_ids(["WNA", "ENA"])
    assert len(ids) == 2
    assert all(isinstance(i, int) for i in ids)
    np.testing.assert_array_equal(sorted(mask.region_map[i] for i in ids), ["ENA", "WNA"])
