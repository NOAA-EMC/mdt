"""Aggregate verification figures (scorecard, ridgeline, radar, performance, statsmap)."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from mdt.tasks.verification_plots import (
    VERIFICATION_PLOT_TYPES,
    build_statistics_table,
    contingency_table,
    generate_verification_plot,
    paired_frame,
)

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")


def _paired_ds(n_side=40, regions=("AAA", "BBB"), nan_pair=True):
    """Synthetic paired point data with a region label (two halves)."""
    rng = np.random.default_rng(3)
    n = n_side * len(regions)
    obs = rng.normal(280.0, 8.0, n)
    mod = obs + rng.normal(1.0, 2.0, n)
    if nan_pair:
        mod[0] = np.nan
    labels = np.repeat(list(regions), n_side)
    ds = xr.Dataset(
        {"temperature": ("time", obs), "TMP": ("time", mod)},
        coords={"time": pd.date_range("2026-05-01", periods=n, freq="3h")},
    )
    ds["region"] = ("time", labels)
    return ds


def _multi_model_ds(n_side=30, regions=("AAA", "BBB"), models=("gcafs", "gefs")):
    """Two models paired against one observation set (model dimension present)."""
    rng = np.random.default_rng(11)
    n = n_side * len(regions)
    obs = rng.normal(280.0, 8.0, n)
    labels = np.repeat(list(regions), n_side)
    mod = np.stack([obs + rng.normal(offset, 2.0, n) for offset in (-1.0, 1.5)])
    ds = xr.Dataset(
        {"temperature": (("time",), obs), "TMP": (("model", "time"), mod)},
        coords={"time": pd.date_range("2026-05-01", periods=n, freq="3h"), "model": list(models)},
    )
    ds["region"] = ("time", labels)
    return ds


def test_paired_frame_adds_model_column():
    """A model dimension is broadcast into a column so figures can compare models."""
    frame = paired_frame(_multi_model_ds(), "temperature", "TMP", "region")
    assert "model" in frame
    assert set(frame["model"]) == {"gcafs", "gefs"}
    assert len(frame) == 2 * 60


def test_paired_frame_aligns_model_and_region_labels():
    """Labels follow the same dimension order as the flattened values."""
    data = _multi_model_ds(n_side=3)
    frame = paired_frame(data, "temperature", "TMP", "region")
    for model in data.model.values:
        for region in ("AAA", "BBB"):
            subset = frame[(frame["model"] == model) & (frame["region"] == region)]
            expected = data["TMP"].sel(model=model).where(data["region"] == region, drop=True)
            np.testing.assert_array_equal(subset["mod"].to_numpy(), expected.values)


def test_paired_frame_subsamples_per_model():
    """Per-model subsampling keeps every model represented."""
    frame = paired_frame(_multi_model_ds(), "temperature", "TMP", "region", max_points=20)
    assert set(frame["model"]) == {"gcafs", "gefs"}
    assert len(frame) == 20


def test_build_statistics_table_flattens_model_nesting():
    """{model: {region: {metric: value}}} becomes per-model series rows."""
    named = {
        "stats_temp": {
            "gcafs": {"AAA": {"rmse": 2.0}, "BBB": {"rmse": 3.0}},
            "gefs": {"AAA": {"rmse": 1.5}, "BBB": {"rmse": 2.5}},
        }
    }
    table = build_statistics_table(named, {"stats_temp": "T2m"})
    assert set(table["variable"]) == {"T2m [gcafs]", "T2m [gefs]"}
    assert set(table["region"]) == {"AAA", "BBB"}
    assert len(table) == 4


def test_build_statistics_table_flattens_model_without_regions():
    """{model: {metric: value}} is only read as models when told so.

    Two-level nesting is shape-identical to per-region output, so the caller
    must name the models; without them the keys stay regions (the behaviour
    every single-model configuration depends on).
    """
    named = {"stats_temp": {"gcafs": {"rmse": 2.0, "mb": -0.5}, "gefs": {"rmse": 1.5, "mb": 0.1}}}
    table = build_statistics_table(named, {"stats_temp": "T2m"}, models=["gcafs", "gefs"])
    assert set(table["variable"]) == {"T2m [gcafs]", "T2m [gefs]"}
    assert set(table["region"]) == {"global"}
    assert len(table) == 4

    # Default reading (no `models`): the same shape is per-region.
    default_table = build_statistics_table(named, {"stats_temp": "T2m"})
    assert set(default_table["variable"]) == {"T2m"}
    assert set(default_table["region"]) == {"gcafs", "gefs"}


def test_ridgeline_renders_both_models(tmp_path):
    """A multi-model ridgeline carries one ridge per model per region."""
    target = tmp_path / "ridge_multi.png"
    generate_verification_plot("ridge", "ridgeline", _multi_model_ds(), {"savename": str(target), "obs_var": "temperature", "mod_var": "TMP"})
    assert target.is_file()


def test_radar_renders_one_chart_with_both_models(tmp_path):
    """Multi-model radar puts every model on a single polar axis."""
    target = tmp_path / "radar_multi.png"
    data = _multi_model_ds()
    data["TMP"].loc[{"model": "gcafs", "time": data.time.values[0]}] = np.nan
    data["TMP"].loc[{"model": "gefs", "time": data.time.values[1]}] = np.inf
    saved = generate_verification_plot(
        "radar",
        "radar",
        data,
        {"savename": str(target), "obs_var": "temperature", "mod_var": "TMP"},
    )
    assert saved == [str(target)]
    assert target.is_file()


def test_radar_skips_invalid_pairs_per_region_and_model(tmp_path, monkeypatch, caplog):
    """Only finite pairs enter metrics, and models without pairs are reported."""
    import sys
    import types

    from mdt.tasks.verification_plots import plot_radar

    data = _multi_model_ds(n_side=4)
    data["TMP"].loc[{"model": "gcafs"}] = np.nan
    data["TMP"].loc[{"model": "gefs", "time": data.time.values[:3]}] = np.nan
    received = []

    class FakeRadar:
        def __init__(self, *, data, **kwargs):
            received.append(data.copy())
            self.ax = None

        def plot(self):
            pass

        def save(self, target):
            pass

        def close(self):
            pass

    monkeypatch.setitem(sys.modules, "monet_plots.plots.radar", types.SimpleNamespace(RadarPlot=FakeRadar))
    result = plot_radar(
        "radar",
        data,
        {"savename": str(tmp_path / "{region}.png"), "obs_var": "temperature", "mod_var": "TMP", "regions": ["AAA", "BBB"], "max_points": 2},
    )

    assert result == [str(tmp_path / "AAA.png"), str(tmp_path / "BBB.png")]
    assert len(received[0]) == 1
    assert all(np.isfinite(frame[["obs", "mod"]].to_numpy()).all() for frame in received)
    assert all(len(frame) <= 2 for frame in received)
    assert "gcafs" in caplog.text
    assert "no valid" in caplog.text


def test_radar_fails_clearly_when_all_pairs_are_invalid(tmp_path, monkeypatch):
    """No chart is reported as successfully produced without any valid pairs."""
    import sys
    import types

    from mdt.tasks.verification_plots import plot_radar

    monkeypatch.setitem(sys.modules, "monet_plots.plots.radar", types.SimpleNamespace(RadarPlot=object))
    data = _paired_ds()
    data["TMP"][:] = np.nan
    with pytest.raises(ValueError, match="no valid.*pairs"):
        plot_radar("radar", data, {"savename": str(tmp_path / "radar.png"), "obs_var": "temperature", "mod_var": "TMP"})


def test_performance_labels_each_model(tmp_path):
    """Multi-model performance diagrams distinguish models in the legend."""
    target = tmp_path / "perf_multi.png"
    generate_verification_plot(
        "perf",
        "performance",
        _multi_model_ds(),
        {"savename": str(target), "obs_var": "temperature", "mod_var": "TMP", "thresholds": [278.0, 285.0]},
    )
    assert target.is_file()


def test_scorecard_renders_per_model_series(tmp_path):
    """A multi-model statistics task yields one scorecard row set per model."""
    target = tmp_path / "sc_multi.png"
    named = {
        "stats_temp": {
            "gcafs": {"AAA": {"rmse": 2.0}, "BBB": {"rmse": 3.0}},
            "gefs": {"AAA": {"rmse": 1.5}, "BBB": {"rmse": 2.5}},
        }
    }
    generate_verification_plot("sc", "scorecard", None, {"savename": str(target)}, named_inputs=named)
    assert target.is_file()


def test_paired_frame_adds_error_and_region():
    """The tidy frame carries obs, mod, error and the region label."""
    frame = paired_frame(_paired_ds(), "temperature", "TMP", "region")
    assert list(frame.columns) == ["obs", "mod", "region", "error"]
    assert {"AAA", "BBB"} == set(frame["region"])
    finite = frame.dropna()
    assert np.allclose(finite["error"], finite["mod"] - finite["obs"])


def test_paired_frame_subsamples_deterministically():
    """max_points keeps the draw reproducible across reruns."""
    ds = _paired_ds()
    first = paired_frame(ds, "temperature", "TMP", max_points=10)
    second = paired_frame(ds, "temperature", "TMP", max_points=10)
    assert len(first) == 10
    pd.testing.assert_frame_equal(first, second)


def test_paired_frame_reports_missing_variable():
    """A misspelled variable names the available ones instead of raising KeyError."""
    with pytest.raises(ValueError, match="available"):
        paired_frame(_paired_ds(), "temperature", "nope")


def test_contingency_table_counts_are_exhaustive():
    """Hits + misses + false alarms + correct negatives cover every pair."""
    frame = pd.DataFrame({"obs": [0.0, 2.0, 0.0, 5.0], "mod": [1.0, 3.0, 0.0, 1.0]})
    table = contingency_table(frame, [1.0])
    row = table.iloc[0]
    assert row["hits"] == 2  # obs>=1 and mod>=1 at indices 1 and 3
    assert row["misses"] == 0
    assert row["false_alarms"] == 1  # index 0
    assert row["correct_negatives"] == 1  # index 2
    assert row[["hits", "misses", "false_alarms", "correct_negatives"]].sum() == 4


def test_contingency_table_needs_a_threshold():
    """An event diagram without an event definition is a config error."""
    with pytest.raises(ValueError, match="threshold"):
        contingency_table(pd.DataFrame({"obs": [1.0], "mod": [1.0]}), [])


def test_build_statistics_table_flattens_regions():
    """Nested per-region statistics become one row per region and metric."""
    table = build_statistics_table({"s1": {"AAA": {"rmse": 1.0, "mb": -0.5}, "BBB": {"rmse": 2.0, "mb": 0.1}}})
    assert len(table) == 4
    assert set(table["region"]) == {"AAA", "BBB"}
    assert set(table["metric"]) == {"rmse", "mb"}


def test_build_statistics_table_labels_variables():
    """Explicit labels name the series; they default to the task name."""
    table = build_statistics_table({"stats_temp": {"rmse": 1.0}, "stats_wind": {"rmse": 2.0}}, {"stats_temp": "T"})
    assert set(table["variable"]) == {"T", "stats_wind"}
    assert set(table["region"]) == {"global"}


def test_build_statistics_table_skips_non_finite():
    """NaN and vector statistics are dropped rather than colouring a cell."""
    table = build_statistics_table({"s": {"rmse": np.nan, "mb": 1.0, "field": np.arange(3)}})
    assert set(table["metric"]) == {"mb"}


def test_ridgeline_writes_a_figure(tmp_path):
    """Ridgeline renders from paired data, grouped by region."""
    target = tmp_path / "ridge.png"
    generate_verification_plot(
        "ridge",
        "ridgeline",
        _paired_ds(),
        {"savename": str(target), "obs_var": "temperature", "mod_var": "TMP"},
    )
    assert target.is_file()
    assert target.stat().st_size > 0


def test_radar_writes_one_figure_per_region(tmp_path):
    """Radar honours the {region} placeholder, one chart per region."""
    target = tmp_path / "radar_{region}.png"
    saved = generate_verification_plot(
        "radar",
        "radar",
        _paired_ds(),
        {"savename": str(target), "obs_var": "temperature", "mod_var": "TMP", "regions": ["AAA", "BBB"]},
    )
    assert len(saved) == 2
    assert (tmp_path / "radar_AAA.png").is_file()
    assert (tmp_path / "radar_BBB.png").is_file()


def test_performance_writes_a_figure(tmp_path):
    """Performance diagram plots one point per threshold."""
    target = tmp_path / "perf.png"
    saved = generate_verification_plot(
        "perf",
        "performance",
        _paired_ds(),
        {"savename": str(target), "obs_var": "temperature", "mod_var": "TMP", "thresholds": [278.0, 285.0]},
    )
    assert saved == [str(target)]
    assert target.is_file()
    assert target.stat().st_size > 0


def test_performance_requires_thresholds():
    """Without an event definition the figure cannot be built."""
    with pytest.raises(ValueError, match="thresholds"):
        generate_verification_plot("perf", "performance", _paired_ds(), {"obs_var": "temperature", "mod_var": "TMP"})


def test_scorecard_writes_a_figure(tmp_path):
    """Scorecard renders a region x variable grid from statistics results."""
    target = tmp_path / "scorecard.png"
    named = {
        "stats_temp": {"AAA": {"rmse": 1.0}, "BBB": {"rmse": 3.0}},
        "stats_wind": {"AAA": {"rmse": 2.0}, "BBB": {"rmse": 1.5}},
    }
    generate_verification_plot("sc", "scorecard", None, {"savename": str(target), "value": "rmse"}, named_inputs=named)
    assert target.is_file()
    assert target.stat().st_size > 0


def test_scorecard_defaults_to_region_by_metric_for_one_task(tmp_path):
    """A single statistics task yields a region x metric grid, not one column."""
    target = tmp_path / "scorecard_single.png"
    named = {"stats_temp": {"AAA": {"rmse": 1.0, "mb": -0.5}, "BBB": {"rmse": 3.0, "mb": 0.2}}}
    generate_verification_plot("sc1", "scorecard", None, {"savename": str(target)}, named_inputs=named)
    assert target.is_file()
    assert target.stat().st_size > 0


def test_scorecard_unknown_metric_lists_available():
    """A misspelled metric reports what the run actually produced."""
    with pytest.raises(ValueError, match="available"):
        generate_verification_plot("sc", "scorecard", None, {"value": "nope"}, named_inputs={"s": {"AAA": {"rmse": 1.0}}})


def test_statsmap_routes_fields_to_the_spatial_renderer(tmp_path):
    """A statistics field (per-cell RMSE) is mapped through the spatial path."""
    field = xr.DataArray(
        np.linspace(0, 3, 12).reshape(3, 4),
        dims=("lat", "lon"),
        coords={"lat": [-30.0, 0.0, 30.0], "lon": [0.0, 90.0, 180.0, 270.0]},
        name="rmse",
    )
    target = tmp_path / "statmap.png"
    generate_verification_plot("sm", "statsmap", {"rmse": field}, {"savename": str(target)})
    assert target.is_file()
    assert target.stat().st_size > 0


def test_verification_plot_types_are_registered():
    """The dispatch set and the builders stay in sync."""
    from mdt.tasks.verification_plots import _BUILDERS

    assert set(_BUILDERS) == set(VERIFICATION_PLOT_TYPES)


def test_unknown_verification_type_names_the_valid_set():
    """An unknown type lists the supported figures."""
    with pytest.raises(ValueError, match="expected one of"):
        generate_verification_plot("x", "nope", None, {})


def test_concurrent_plot_class_lookup_does_not_deadlock():
    """Worker threads resolving plot classes at once must not deadlock.

    Regression: unguarded dynamic imports of ``monet_plots.plots.*`` from
    several threads raised
    ``_DeadlockError('monet_plots.plots.performance_diagram')`` on the global
    verification run, which also left modules unregistered so later lookups
    failed with "Could not find a plot class".
    """
    import threading

    from mdt.tasks.plotting import _find_plot_class

    results: dict[str, str] = {}
    errors: list[tuple[str, Exception]] = []

    def resolve(plot_type: str) -> None:
        try:
            results[plot_type] = _find_plot_class(plot_type).__name__
        except Exception as exc:
            errors.append((plot_type, exc))

    plot_types = ["taylor", "performance", "scorecard", "ridgeline", "radar", "timeseriesstat", "spatial"]
    threads = [threading.Thread(target=resolve, args=(plot_type,)) for plot_type in plot_types]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=120)

    assert not errors
    assert results["taylor"] == "TaylorDiagramPlot"
    assert results["performance"] == "PerformanceDiagramPlot"
    assert len(results) == len(plot_types)
