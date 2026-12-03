"""Tests for lead-scoped workflow configuration and graph expansion."""

import pytest
import yaml

from mdt.config import ConfigParser
from mdt.dag import DAGBuilder


def _configuration(tmp_path, **overrides):
    config = {
        "data": {name: {"type": "netcdf"} for name in ("model", "obs")},
        "pairing": {
            "first": {"source": "model", "target": "obs", "forecast_leads": ["0h", "1h"], "kwargs": {"time_tolerance": "30min"}},
            "second": {"source": "model", "target": "obs", "forecast_leads": ["60min", "0s"], "kwargs": {"time_tolerance": "0s"}},
        },
        "combine": {"joined": {"sources": ["second", "first"]}},
        "statistics": {"scores": {"input": "joined", "metrics": ["rmse"], "kwargs": {"savename": "results/scores.csv"}}},
        "plots": {"figure": {"input": "scores", "kwargs": {"savename": "results/figure.png"}}},
        "save": {"result": {"input": "joined", "backend": "zarr", "url": "results/pairs.zarr"}},
        "execution": {
            "orchestrator": "dask",
            "clusters": {"compute": {"mode": "allocation"}},
            "allocation": {"worker_memory_limit": "1GB", "worker_local_directory": "/tmp"},
            "bounded_run": {"checkpoint_dir": "/tmp"},
        },
    }
    for path, value in overrides.items():
        *ancestors, key = path.split(".")
        parent = config
        for ancestor in ancestors:
            parent = parent[ancestor]
        parent[key] = value
    filename = tmp_path / "workflow.yaml"
    filename.write_text(yaml.safe_dump(config))
    return ConfigParser(filename)


def test_leads_clone_descendants_and_share_loads(tmp_path):
    """Clone consumers while retaining original names and shared inputs."""
    config = _configuration(tmp_path)
    graph = DAGBuilder(config).build()
    assert set(graph) == {"load_model", "load_obs"} | {
        f"{node}__lead-{lead}s"
        for lead in (0, 3600)
        for node in ("pair_first", "pair_second", "combine_joined", "stats_scores", "plot_figure", "save_result")
    }
    for lead in (0, 3600):
        suffix = f"__lead-{lead}s"
        assert list(graph.predecessors(f"pair_first{suffix}")) == ["load_model", "load_obs"]
        assert list(graph.predecessors(f"combine_joined{suffix}")) == [f"pair_second{suffix}", f"pair_first{suffix}"]
        assert list(graph.predecessors(f"plot_figure{suffix}")) == [f"stats_scores{suffix}"]
        assert graph.nodes[f"pair_first{suffix}"]["name"] == "first"
        assert graph.nodes[f"pair_first{suffix}"]["forecast_lead"] == lead
        assert graph.nodes[f"stats_scores{suffix}"]["kwargs"]["savename"] == f"results/scores{suffix}.csv"
        assert graph.nodes[f"plot_figure{suffix}"]["kwargs"]["savename"] == f"results/figure{suffix}.png"
        assert graph.nodes[f"save_result{suffix}"]["url"] == f"results/pairs{suffix}.zarr"
    assert config.plots["figure"]["kwargs"]["savename"] == "results/figure.png"


@pytest.mark.parametrize(
    ("override", "value", "message"),
    [
        ("pairing.first.forecast_leads", ["1h", "60min"], "duplicate"),
        ("pairing.first.forecast_leads", ["500ms"], "whole seconds"),
        ("pairing.first.forecast_leads", ["-1h"], "nonnegative"),
        ("pairing.first.forecast_leads", [3600], "duration string"),
        ("pairing.first.forecast_leads", [], "non-empty"),
        ("pairing.first.kwargs", {}, "time_tolerance"),
        ("pairing.first.kwargs.time_tolerance", "NaT", "time_tolerance"),
        ("pairing.first.kwargs.time_tolerance", "-1s", "time_tolerance"),
        ("pairing.first.kwargs.interp_time", True, "interp_time"),
        ("execution.bounded_run", None, "bounded_run"),
    ],
)
def test_forecast_pairing_rejects_invalid_config(tmp_path, override, value, message):
    """Reject lead configurations that cannot select a bounded stream."""
    with pytest.raises(ValueError, match=message):
        _configuration(tmp_path, **{override: value})


def test_combine_rejects_mismatched_leads(tmp_path):
    """Require the same normalized leads from every combine input."""
    config = _configuration(tmp_path, **{"pairing.second.forecast_leads": ["2h"]})
    with pytest.raises(ValueError, match="combine_joined.*lead sets"):
        DAGBuilder(config).build()


def test_combine_rejects_mixed_scoped_and_unscoped_parents(tmp_path):
    """Reject combines that would mix separate leads with ordinary pairings."""
    config = _configuration(tmp_path, **{"pairing.second": {"source": "model", "target": "obs"}})
    with pytest.raises(ValueError, match="combine_joined.*scoped and unscoped"):
        DAGBuilder(config).build()


def test_default_plot_path_can_collide_with_explicit_unscoped_plot(tmp_path):
    """Detect an unscoped writer targeting a lead-scoped default plot path."""
    plots = {
        "figure": {"input": "scores"},
        "ordinary": {"input": "model", "kwargs": {"savename": "./figure__lead-0s.png"}},
    }
    config = _configuration(tmp_path, plots=plots)
    with pytest.raises(ValueError, match="output collision(?=.*plot_figure__lead-0s)(?=.*plot_ordinary)"):
        DAGBuilder(config).build()


def test_forecast_manifest_is_resolved_relative_to_config(tmp_path):
    """Resolve manifest paths from the directory of the input YAML."""
    config = _configuration(tmp_path, **{"data.model.kwargs": {"forecast_manifest": "metadata/manifest.json"}})
    assert config.data["model"]["kwargs"]["forecast_manifest"] == str(tmp_path / "metadata" / "manifest.json")


def test_forecast_manifest_requires_prep_store_when_virtualizing(tmp_path):
    """Require materialization for manifest-backed sources."""
    with pytest.raises(ValueError, match=r"forecast_manifest.*prep\.store_dir"):
        _configuration(
            tmp_path,
            **{"data.model.kwargs": {"forecast_manifest": "manifest.json"}, "data.model.zarr_store": {"enabled": True}},
        )
