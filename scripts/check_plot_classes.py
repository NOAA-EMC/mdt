"""Ad-hoc check: every plot type the configs use resolves to a class."""

from mdt.tasks.plotting import _find_plot_class

for name in [
    "taylor",
    "spatial",
    "spatial_bias_scatter",
    "timeseriesstat",
    "radar",
    "ridgeline",
    "scorecard",
    "performance",
    "temporal_scorecard",
    "scatter",
]:
    print(name, "->", _find_plot_class(name).__name__)
