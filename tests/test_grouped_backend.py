"""Grouped sufficient-statistics backend (flox-accelerated) tests."""

import numpy as np
import pytest
import xarray as xr

from mdt.tasks.grouped_stats import compute_grouped_metrics, supported_metrics


def _two_region_ds(nan_pair=True):
    """Two-region paired dataset (left half 'AAA', right half 'BBB')."""
    rng = np.random.default_rng(0)
    nt, ny, nx = 4, 6, 7
    obs = rng.random((nt, ny, nx)) * 10 + 270
    mod = obs + rng.normal(0, 2.0, obs.shape)
    if nan_pair:
        mod[0, 0, 0] = np.nan
    labels = np.broadcast_to(np.where(np.arange(nx) < nx // 2, "AAA", "BBB"), (nt, ny, nx))
    ds = xr.Dataset(
        {"obs": (("time", "lat", "lon"), obs), "mod": (("time", "lat", "lon"), mod)},
        coords={"time": range(nt), "lat": range(ny), "lon": range(nx)},
    )
    group = xr.DataArray(labels, dims=("time", "lat", "lon"), name="region", coords={"time": ds.time})
    return ds, group


def test_supported_metrics_split():
    """Metric classification names what can and cannot use the grouped path."""
    derivable, unsupported = supported_metrics(["rmse", "mb", "mae", "r2", "corr", "ioa_m", "nse", "fac2", "wasserstein", "fss"])
    assert derivable == ["rmse", "mb", "mae", "r2", "corr", "ioa_m", "nse"]
    assert set(unsupported) == {"fac2", "wasserstein", "fss"}


def test_grouped_matches_monet_stats():
    """Every derivable metric equals monet_stats computed per region."""
    import monet_stats as ms

    ds, group = _two_region_ds()
    metrics = ["rmse", "mb", "mae", "r2", "corr", "ioa_m", "nse"]
    got = compute_grouped_metrics(ds, group, metrics, "obs", "mod")
    refs = {"rmse": ms.rmse, "mb": ms.MB, "mae": ms.mae, "r2": ms.R2, "corr": ms.AC, "ioa_m": ms.IOA_m, "nse": ms.NSE}
    for metric in metrics:
        for region in ("AAA", "BBB"):
            mask = group == region
            o = ds["obs"].where(mask).values.ravel()
            m = ds["mod"].where(mask).values.ravel()
            valid = np.isfinite(o) & np.isfinite(m)
            ref = float(np.asarray(refs[metric](o[valid], m[valid])).ravel()[0])
            assert float(got[metric][region]) == pytest.approx(ref, rel=1e-10), f"{metric} {region}"


def test_grouped_reports_sample_counts():
    """A per-group 'n' is available and excludes invalid pairs (SC-003)."""
    ds, group = _two_region_ds(nan_pair=True)
    got = compute_grouped_metrics(ds, group, ["n"], "obs", "mod")
    total = sum(float(v) for v in got["n"].values())
    assert total == ds["obs"].size - 1  # one NaN pair excluded from the count


def test_grouped_area_weights():
    """Area weights change the result, and match a weighted reference."""
    ds, group = _two_region_ds()
    # Weight by latitude band so the reduction is area-aware (FR-007).
    w = np.abs(np.cos(np.deg2rad(ds.lat.values)))[None, :, None] * np.ones_like(ds["obs"].values)
    ds["area"] = (("time", "lat", "lon"), w)
    weighted = compute_grouped_metrics(ds, group, ["mb"], "obs", "mod", weights="area")
    unweighted = compute_grouped_metrics(ds, group, ["mb"], "obs", "mod")
    assert float(weighted["mb"]["AAA"]) != float(unweighted["mb"]["AAA"])
    # Independent weighted reference for the comparison.
    mask = group == "AAA"
    o = ds["obs"].where(mask).values.ravel()
    m = ds["mod"].where(mask).values.ravel()
    ww = ds["area"].where(mask).values.ravel()
    valid = np.isfinite(o) & np.isfinite(m)
    ref = float(np.sum(ww[valid] * (m[valid] - o[valid])) / np.sum(ww[valid]))
    assert float(weighted["mb"]["AAA"]) == pytest.approx(ref, rel=1e-10)


def test_grouped_uses_flox_when_available():
    """The grouped reduction goes through xarray's flox path."""
    import importlib.util

    if importlib.util.find_spec("flox") is None:
        pytest.skip("flox not installed")
    ds, group = _two_region_ds()
    with xr.set_options(use_flox=True):
        fast = compute_grouped_metrics(ds, group, ["rmse"], "obs", "mod")
    with xr.set_options(use_flox=False):
        slow = compute_grouped_metrics(ds, group, ["rmse"], "obs", "mod")
    for region in ("AAA", "BBB"):
        # flox and the classic path sum in different orders; agreement is
        # float-level, not bit-level.
        assert float(fast["rmse"][region]) == pytest.approx(float(slow["rmse"][region]), rel=1e-10)


def test_grouped_result_keyed_by_region_label():
    """Results are keyed by group label so the table writer can use them."""
    ds, group = _two_region_ds()
    got = compute_grouped_metrics(ds, group, ["mb"], "obs", "mod")
    assert set(got["mb"]) == {"AAA", "BBB"}


@pytest.mark.parametrize("dim", ["time", ["time"]])
@pytest.mark.parametrize("chunked", [False, True])
def test_regional_statistics_preserve_dimensions_not_reduced(dim, chunked, tmp_path):
    """A time-only regional RMSE remains a spatial field for map plots."""
    from mdt.tasks.statistics import compute_statistics

    obs = np.zeros((2, 2, 3))
    mod = np.array([[[1, 2, 3], [4, 5, 6]], [[3, 4, 5], [6, 7, 8]]], dtype=float)
    labels = np.array([["AAA", "BBB", "AAA"], ["BBB", "BBB", "AAA"]])
    ds = xr.Dataset(
        {
            "obs": (("time", "lat", "lon"), obs),
            "mod": (("time", "lat", "lon"), mod),
            "region": (("lat", "lon"), labels),
        },
        coords={"time": [0, 1], "lat": [10, 20], "lon": [30, 40, 50]},
    )
    if chunked:
        pytest.importorskip("dask")
        ds = ds.chunk({"time": 1, "lat": 1, "lon": 2})
    results = compute_statistics(
        "stats",
        ["rmse"],
        ds,
        {"regions": ["AAA"], "dim": dim, "savename": str(tmp_path / "stats_{region}.csv")},
    )

    assert set(results) == {"AAA"}
    field = results["AAA"]["rmse"]
    expected = np.sqrt((ds["mod"].where(ds["region"].compute() == "AAA", drop=True) ** 2).mean("time"))
    xr.testing.assert_allclose(field, expected)


@pytest.mark.parametrize("chunked", [False, True])
@pytest.mark.parametrize("use_flox", [False, True])
def test_second_pass_ignores_missing_region_labels(chunked, use_flox):
    """Unlabelled grid cells must not be selected from the grouped index."""
    if chunked:
        pytest.importorskip("dask")
    if use_flox:
        pytest.importorskip("flox")
    obs = np.array([[[1., 2., 50.], [3., 4., 60.]], [[2., 4., 70.], [5., 8., 80.]]])
    mod = np.array([[[2., 1., 500.], [4., 2., 600.]], [[3., 5., 700.], [6., 7., 800.]]])
    weights = np.array([[1., 2., 1.], [3., 4., 1.]])
    labels = np.array([["AAA", "AAA", None], ["BBB", "BBB", None]], dtype=object)
    ds = xr.Dataset({
        "obs": (("time", "lat", "lon"), obs),
        "mod": (("time", "lat", "lon"), mod),
        "area": (("lat", "lon"), weights),
        "ipcc_ar6": (("lat", "lon"), labels),
    })
    if chunked:
        ds = ds.chunk({"time": 1, "lat": 1, "lon": 2})
    group = ds["ipcc_ar6"]

    with xr.set_options(use_flox=use_flox):
        got = compute_grouped_metrics(ds, group, ["ioa_m", "nse", "n"], "obs", "mod", weights="area")

    for region in ("AAA", "BBB"):
        mask = np.broadcast_to(labels == region, obs.shape)
        o, m = obs[mask], mod[mask]
        w = np.broadcast_to(weights, obs.shape)[mask]
        mean = np.average(o, weights=w)
        sse = np.sum(w * (m - o) ** 2)
        ioa_den = np.sum(w * (np.abs(m - mean) + np.abs(o - mean)) ** 2)
        nse_den = np.sum(w * (o - mean) ** 2)
        assert float(got["ioa_m"][region]) == pytest.approx(1 - sse / ioa_den)
        assert float(got["nse"][region]) == pytest.approx(1 - sse / nse_den)
        assert float(got["n"][region]) == o.size
    assert set(got["n"]) == {"AAA", "BBB"}


def test_grouped_accepts_chunked_labels():
    """Lazy data with a chunked group label must not fail flox's labels check.

    Regression: ``groupby(chunked_label).sum()`` raises "Please pass `labels`
    to UniqueGrouper when grouping by a chunked array". The backend loads the
    (integer) label array into memory and must match the eager result.
    """
    pytest.importorskip("dask")
    ds, group = _two_region_ds()
    metrics = ["rmse", "mb", "mae", "r2", "corr", "ioa_m", "nse", "n"]
    eager = compute_grouped_metrics(ds, group, metrics, "obs", "mod")

    lazy_ds = ds.chunk({"time": 2, "lat": 3, "lon": 4})
    lazy_group = group.chunk({"time": 2, "lat": 3, "lon": 4})
    assert getattr(lazy_group.data, "chunks", None) is not None
    lazy = compute_grouped_metrics(lazy_ds, lazy_group, metrics, "obs", "mod")

    for metric in metrics:
        for region in ("AAA", "BBB"):
            assert float(lazy[metric][region]) == pytest.approx(float(eager[metric][region]), rel=1e-10)
