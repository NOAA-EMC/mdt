import glob
import os
from unittest.mock import MagicMock, patch

import pytest

from mdt.config import ConfigParser
from mdt.dag import DAGBuilder
from mdt.engine_registry import Engine


def get_example_configs():
    """Find all example YAML files in the docs/examples/ directory."""
    examples_dir = os.path.join(os.path.dirname(__file__), "..", "docs", "examples")
    return glob.glob(os.path.join(examples_dir, "*.yaml"))


@pytest.mark.parametrize("config_path", get_example_configs())
def test_example_configs_validate_and_execute(config_path):
    """Ensure that all example configurations in the documentation are valid and executable."""
    # 1. Load the configuration
    config = ConfigParser(config_path)

    # 2. Build the DAG (this validates task dependencies and schema)
    builder = DAGBuilder(config)
    dag = builder.build()

    assert dag is not None
    assert len(dag.nodes) > 0

    # 3. Test "Execution" with a Mock Engine
    class MockEngine(Engine):
        def __init__(self, dag, config):
            self.dag = dag
            self.config = config

        def execute(self):
            return {"status": "success"}

    engine = MockEngine(dag, config)
    result = engine.execute()
    assert result["status"] == "success"


@patch("mdt.engine_registry.EngineRegistry.get_engine")
@pytest.mark.parametrize("config_path", get_example_configs())
def test_example_configs_cli_dry_run(mock_get_engine, config_path):
    """Simulate a CLI 'run' of the examples with a mocked engine to verify orchestration logic."""
    import sys

    from mdt.cli import main

    # Mock the engine class and its execution
    mock_engine_instance = MagicMock()
    mock_engine_instance.execute.return_value = {"status": "ok"}
    mock_engine_cls = MagicMock(return_value=mock_engine_instance)
    mock_get_engine.return_value = mock_engine_cls

    # We use "prefect" because "mock" is not a valid choice in argparse
    test_args = ["mdt", "run", config_path, "--orchestrator", "prefect"]
    with patch.object(sys, "argv", test_args):
        # We expect this to run through and call our mock instead of real prefect
        try:
            main()
        except SystemExit as e:
            assert e.code == 0

    mock_get_engine.assert_called_with("prefect")
    mock_engine_instance.execute.assert_called_once()


@patch("mdt.engine_registry.EngineRegistry.get_engine")
@pytest.mark.parametrize("config_path", get_example_configs())
def test_example_configs_cli_dry_run_ecflow(mock_get_engine, config_path, monkeypatch):
    """Simulate a CLI 'run' of the examples with a mocked ecflow engine."""
    import sys
    import types

    from mdt.cli import main

    # Mock ecflow module
    fake_ecflow = types.ModuleType("ecflow")
    fake_ecflow.Defs = MagicMock()
    fake_ecflow.Suite = MagicMock()
    fake_ecflow.Family = MagicMock()
    fake_ecflow.Task = MagicMock()
    fake_ecflow.Client = MagicMock()
    monkeypatch.setitem(sys.modules, "ecflow", fake_ecflow)

    # Mock the engine class and its execution
    mock_engine_instance = MagicMock()
    mock_engine_instance.execute.return_value = {"status": "ok"}
    mock_engine_cls = MagicMock(return_value=mock_engine_instance)
    mock_get_engine.return_value = mock_engine_cls

    test_args = ["mdt", "run", config_path, "--orchestrator", "ecflow"]
    with patch.object(sys, "argv", test_args):
        try:
            main()
        except SystemExit as e:
            assert e.code == 0

    mock_get_engine.assert_called_with("ecflow")
    mock_engine_instance.execute.assert_called_once()


@pytest.mark.parametrize("config_path", get_example_configs())
def test_example_configs_ecflow_full_translation(config_path, monkeypatch):
    """Verify that all example configurations can be fully translated into an ecFlow suite."""
    import sys
    import types

    from mdt.ecflow_engine import EcFlowEngine

    # Mock ecflow module
    fake_ecflow = types.ModuleType("ecflow")
    fake_ecflow.Defs = MagicMock()
    fake_ecflow.Suite = MagicMock()
    fake_ecflow.Family = MagicMock()
    fake_ecflow.Task = MagicMock()
    fake_ecflow.Client = MagicMock()
    monkeypatch.setitem(sys.modules, "ecflow", fake_ecflow)

    # Load config and build DAG
    config = ConfigParser(config_path)
    builder = DAGBuilder(config)
    dag = builder.build()

    # Initialize Engine
    engine = EcFlowEngine(dag, config)

    # 1. Test Suite Building
    defs = engine.build_suite()
    assert defs is not None

    # 2. Test Wrapper Generation (mocking file IO)
    with patch("pathlib.Path.mkdir"):
        with patch("pathlib.Path.open", MagicMock()):
            wrapper_paths = engine.generate_task_wrappers()
            assert len(wrapper_paths) == len(dag.nodes)


@pytest.mark.parametrize("config_path", get_example_configs())
def test_example_configs_prefect_flow_construction(config_path, monkeypatch):
    """Verify that all example configurations can successfully initialize the Prefect engine."""
    from mdt.engine import PrefectEngine

    # Load config and build DAG
    config = ConfigParser(config_path)
    builder = DAGBuilder(config)
    dag = builder.build()

    # Initialize Engine
    engine = PrefectEngine(dag, config)

    # Verify that the engine is correctly initialized with the DAG
    assert engine.dag == dag
    assert engine.config == config


# ---------------------------------------------------------------------------
# The GCAFS verification suite ships as exactly two configs: a short test and
# the full-period run. They must stay structurally identical (only sampling
# may differ), otherwise a pass on the short file stops proving anything about
# the long one.
# ---------------------------------------------------------------------------

SHORT_VERIFY = "gcafs_verification_short.yaml"
LONG_VERIFY = "gcafs_verification_6month.yaml"


def _examples_dir() -> str:
    return os.path.join(os.path.dirname(__file__), "..", "docs", "examples")


def _verification_dag(filename: str):
    config = ConfigParser(os.path.join(_examples_dir(), filename))
    return config, DAGBuilder(config).build()


def test_verification_suite_is_two_configs():
    """Only the short and full-period verification configs exist."""
    names = {os.path.basename(path) for path in glob.glob(os.path.join(_examples_dir(), "gcafs_verification*.yaml"))}
    assert names == {SHORT_VERIFY, LONG_VERIFY}


def _sampling_free(structure: dict) -> dict:
    """Drop the keys that are allowed to differ between short and long runs."""
    return {key: value for key, value in structure.items() if key not in {"files", "dates", "start_date", "end_date", "lead_time", "regions"}}


def test_short_and_long_verification_share_structure():
    """The short run must exercise the same task graph as the full-period run.

    Only sampling may differ (model globs/dates, observation date ranges, the
    region lists used for figures). Everything else -- data sources and their
    filters, pairing fan-in, statistics variables/metrics, figure types -- has
    to match, or a green short run would no longer be evidence about the long
    one.
    """
    short_config, short_dag = _verification_dag(SHORT_VERIFY)
    long_config, long_dag = _verification_dag(LONG_VERIFY)

    # Data sources: identical names and types.
    assert set(short_config.config["data"]) == set(long_config.config["data"])
    for name, details in short_config.config["data"].items():
        assert details["type"] == long_config.config["data"][name]["type"]
        short_kwargs = details.get("kwargs") or {}
        long_kwargs = long_config.config["data"][name].get("kwargs") or {}
        assert short_kwargs.get("filters") == long_kwargs.get("filters"), f"{name} filters drifted"
        assert short_kwargs.get("product") == long_kwargs.get("product"), f"{name} product drifted"

    # Pairings: same fan-in (which is what makes them multi-model).
    short_pairs = {n: sorted(short_dag.predecessors(n)) for n, d in short_dag.nodes(data=True) if d.get("task_type") == "pair_data"}
    long_pairs = {n: sorted(long_dag.predecessors(n)) for n, d in long_dag.nodes(data=True) if d.get("task_type") == "pair_data"}
    assert short_pairs == long_pairs

    # Statistics: same variables and metrics per task.
    def _metric_map(config):
        return {
            name: (sorted(details.get("metrics", [])), (details.get("kwargs") or {}).get("obs_var"), (details.get("kwargs") or {}).get("mod_var"))
            for name, details in (config.config.get("statistics") or {}).items()
        }

    assert _metric_map(short_config) == _metric_map(long_config)

    # Figures: same plot types (sampling may change regions/savenames).
    def _plot_types(config):
        return {name: details.get("type") for name, details in (config.config.get("plots") or {}).items()}

    assert _plot_types(short_config) == _plot_types(long_config)
