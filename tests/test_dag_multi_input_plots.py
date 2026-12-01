"""Multi-input plot wiring: a scorecard consumes several statistics tasks."""

import pytest

from mdt.dag import DAGBuilder


class DummyConfig:
    """Mock MDT config object for DAG builder testing."""

    def __init__(self, data_dict, statistics, plots):
        self.data = data_dict
        self.execution = {"default_cluster": "compute"}
        self.pairing = {"pair_a": {"source": "model", "target": "obs", "method": "nearest"}}
        self.combine = {}
        self.statistics = statistics
        self.plots = plots
        self.reductions = {}


def _data_dict():
    return {
        "model": {"type": "gefs", "kwargs": {"files": ["/tmp/model.grib2"]}},
        "obs": {"type": "ghcnh", "family": "ghcnh", "options": {"dates": ["2026-05-01"]}},
    }


def _statistics():
    return {
        "stats_temp": {"input": "pair_a", "metrics": ["rmse"], "kwargs": {"obs_var": "temperature", "mod_var": "TMP"}},
        "stats_wind": {"input": "pair_a", "metrics": ["rmse"], "kwargs": {"obs_var": "wind_speed", "mod_var": "WSPD"}},
    }


def test_multiple_plot_inputs_become_separate_edges():
    """Every reference in a list-style plot input is wired as an edge."""
    plots = {"sc": {"input": ["stats_temp", "stats_wind"], "type": "scorecard", "kwargs": {"value": "rmse"}}}
    graph = DAGBuilder(DummyConfig(_data_dict(), _statistics(), plots)).build()

    node = "plot_sc"
    assert graph.has_node(node)
    assert set(graph.predecessors(node)) == {"stats_stats_temp", "stats_stats_wind"}
    assert graph.nodes[node]["input_names"] == ["stats_temp", "stats_wind"]


def test_single_plot_input_stays_single():
    """A scalar input behaves exactly as before (no input_names attribute)."""
    plots = {"sc": {"input": "stats_temp", "type": "scorecard", "kwargs": {"value": "rmse"}}}
    graph = DAGBuilder(DummyConfig(_data_dict(), _statistics(), plots)).build()

    node = "plot_sc"
    assert list(graph.predecessors(node)) == ["stats_stats_temp"]
    assert "input_names" not in graph.nodes[node]


def test_unresolvable_reference_in_list_is_reported():
    """A bad reference inside a list fails validation with a named error."""
    plots = {"sc": {"input": ["stats_temp", "nope"], "type": "scorecard"}}
    builder = DAGBuilder(DummyConfig(_data_dict(), _statistics(), plots))
    with pytest.raises(ValueError, match="nope"):
        builder.build()


def test_single_reference_list_is_treated_as_one_edge():
    """A one-element list must not gain an input_names attribute."""
    plots = {"sc": {"input": ["stats_temp"], "type": "scorecard"}}
    graph = DAGBuilder(DummyConfig(_data_dict(), _statistics(), plots)).build()

    node = "plot_sc"
    assert list(graph.predecessors(node)) == ["stats_stats_temp"]
    assert "input_names" not in graph.nodes[node]
