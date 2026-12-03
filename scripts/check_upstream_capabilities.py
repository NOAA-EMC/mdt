"""Check that every upstream capability MDT relies on is present in the environment.

MDT names plot classes and metrics by string in its YAML configurations, so a
renamed upstream class or metric only surfaces when a run reaches that task.
This script resolves them up front, turning a mid-run surprise into a
one-second check.

Usage::

    python scripts/check_upstream_capabilities.py

Exits non-zero if anything MDT needs is missing.
"""

from __future__ import annotations

import inspect
import sys

import numpy as np

# Metric names as they appear in MDT configs, paired with the spellings
# monet_stats may export. `d1`/`e1` are lowercase in monet_stats while the rest
# are upper-case, so an exact-case check would report false negatives.
METRIC_CANDIDATES: dict[str, tuple[str, ...]] = {
    "RMSE": ("RMSE",),
    "MB": ("MB",),
    "MAE": ("MAE",),
    "R2": ("R2",),
    "IOA": ("IOA", "IOA_m"),
    "FAC2": ("FAC2",),
    "FSS": ("FSS",),
    "VETS": ("VETS",),
    "E1": ("E1", "e1"),
    "D1": ("d1", "D1"),
    "AC": ("AC",),
    "WassersteinDistance": ("WassersteinDistance", "wassersteindistance"),
}

# Plot types MDT dispatches to, and the class each must resolve to. The expected
# names matter because several monet-plots modules expose a same-named *base*
# class that cannot accept data.
PLOT_CLASSES: dict[str, str] = {
    "spatial": "SpatialImshowPlot",
    "spatial_bias_scatter": "SpatialBiasScatterPlot",
    "scatter": "ScatterPlot",
    "timeseriesstat": "TimeSeriesStatsPlot",
    "taylor": "TaylorDiagramPlot",
    "radar": "RadarPlot",
    "ridgeline": "RidgelinePlot",
    "scorecard": "ScorecardPlot",
    "performance": "PerformanceDiagramPlot",
}


class Reporter:
    """Collect pass/fail results and print them as they arrive."""

    def __init__(self) -> None:
        self.failures: list[str] = []

    def check(self, label: str, condition: bool, detail: str = "") -> None:
        """Record one capability check and print its result."""
        print(f"[{'OK  ' if condition else 'MISS'}] {label} {detail}".rstrip())
        if not condition:
            self.failures.append(label)


def _check_metrics(report: Reporter) -> None:
    import monet_stats

    for logical, candidates in METRIC_CANDIDATES.items():
        found = next((name for name in candidates if hasattr(monet_stats, name)), None)
        detail = f"(exported as {found})" if found else f"(tried {list(candidates)})"
        report.check(f"monet_stats.{logical}", found is not None, detail)


def _check_plot_classes(report: Reporter) -> None:
    from mdt.tasks.plotting import _find_plot_class

    for plot_type, expected in PLOT_CLASSES.items():
        try:
            resolved = _find_plot_class(plot_type).__name__
        except Exception as exc:
            report.check(f"plot class for '{plot_type}'", False, type(exc).__name__)
            continue
        report.check(f"plot class for '{plot_type}'", resolved == expected, f"-> {resolved}")


def _check_constructor_assignments(report: Reporter) -> None:
    """Assert the constructor state that monet-plots' ``plot()`` methods rely on.

    ``ScatterPlot`` and ``TimeSeriesStatsPlot`` previously failed to store their
    own constructor arguments, so ``plot()`` raised AttributeError. MDT uses both
    plot types, so a regression is worth failing loudly here.
    """
    from monet_plots.plots.scatter import ScatterPlot
    from monet_plots.plots.timeseries import TimeSeriesStatsPlot

    scatter_src = inspect.getsource(ScatterPlot.__init__)
    report.check("ScatterPlot.__init__ assigns self.y", "self.y" in scatter_src)

    timeseries_src = inspect.getsource(TimeSeriesStatsPlot.__init__)
    report.check("TimeSeriesStatsPlot.__init__ assigns self.col1", "self.col1" in timeseries_src)
    report.check("TimeSeriesStatsPlot.__init__ assigns self.col2", "self.col2" in timeseries_src)


def _check_radar_metrics(report: Reporter) -> None:
    """Radar must expose the requested metrics and survive degenerate input."""
    from monet_plots.verification_metrics import compute_radar_metrics

    source = inspect.getsource(compute_radar_metrics)
    for metric in ("IOA", "KGE", "CCC", "D1", "E1"):
        report.check(f"compute_radar_metrics handles {metric}", metric.upper() in source.upper())

    # A constant field has zero variance, which used to raise in the correlation
    # path; a real station record can be flat (e.g. a stuck sensor).
    flat = np.ones(10)
    try:
        compute_radar_metrics(flat, flat, metrics=["R", "RMSE", "KGE"])
    except Exception as exc:
        report.check("compute_radar_metrics survives zero variance", False, f"{type(exc).__name__}: {exc}")
    else:
        report.check("compute_radar_metrics survives zero variance", True)


def main() -> int:
    report = Reporter()
    _check_metrics(report)
    _check_constructor_assignments(report)
    _check_radar_metrics(report)
    _check_plot_classes(report)

    print()
    if report.failures:
        print(f"MISSING ({len(report.failures)}): {report.failures}")
        return 1
    print("All upstream capabilities present.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
