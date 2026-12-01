"""Prep-stage tests (feature 001-prep-fixed-allocation, US1).

Scenarios per specs/001-prep-fixed-allocation/quickstart.md §A:
- test_prep_dag_prunes_analysis (FR-002)
- manifest lifecycle / idempotency / resume (FR-003, FR-005)
- summary + exit codes (FR-004)
- local end-to-end cached rerun (SC-002)
"""

import json
import os
import time

import numpy as np
import pytest
import xarray as xr

from mdt.config import ConfigParser
from mdt.dag import DAGBuilder
from mdt.prep import (
    PrepManifest,
    check_caches,
    manifest_path_for,
    run_prep,
)


def _write_config(tmp_path, body):
    path = tmp_path / "wf.yaml"
    path.write_text(body)
    return ConfigParser(str(path))


LOCAL_TWO_SOURCES = """\
data:
  obs:
    type: aeronet
    cluster: compute
    kwargs: {files: dummy_obs}
  model:
    type: gefs
    cluster: compute
    kwargs: {files: dummy_model}
statistics:
  s:
    input: obs
    metrics: [mb]
    kwargs: {obs_var: o, mod_var: m}
plots:
  p:
    input: obs
    type: scatter
    kwargs: {var1: o, var2: m}
execution:
  orchestrator: dask
  clusters:
    compute: {mode: local, workers: 1}
    service: {mode: local, workers: 1}
"""


def _fake_dataset():
    return xr.Dataset(
        {"o": ("x", [1.0, 2.0]), "m": ("x", [1.5, 2.5])},
        coords={"time": ("x", np.array(["2025-08-01", "2025-08-02"], dtype="datetime64[ns]"))},
    )


# --- T007: PrepDAG pruning (FR-002) ---


def test_prep_dag_prunes_analysis(tmp_path):
    """Prep DAG contains only load nodes and derived saves."""
    config = _write_config(tmp_path, LOCAL_TWO_SOURCES)
    dag = DAGBuilder(config).build_prep_dag()
    types = {attrs["task_type"] for _, attrs in dag.nodes(data=True)}
    assert types == {"load_data", "save_data"}
    assert set(dag.nodes) == {"load_obs", "load_model", "prep_save_obs", "prep_save_model"}
    assert dag.nodes["prep_save_obs"]["url"].endswith("obs_prep.zarr")
    assert dag.nodes["prep_save_obs"]["backend"] == "zarr"
    assert list(dag.predecessors("prep_save_obs")) == ["load_obs"]


def test_prep_dag_skips_derived_save_for_local_store_writing_loads(tmp_path):
    """Local loads with a configured store get no derived save."""
    body = LOCAL_TWO_SOURCES.replace(
        "    kwargs: {files: dummy_model}",
        "    kwargs: {files: dummy_model}\n    zarr_store: {enabled: true, backend: icechunk, icechunk_url: ./store_model}",
    )
    config = _write_config(tmp_path, body)
    dag = DAGBuilder(config).build_prep_dag()
    assert "prep_save_model" not in dag.nodes
    assert "prep_save_obs" in dag.nodes


def test_prep_dag_remote_source_materializes_local_zarr(tmp_path):
    """Remote sources download real data to local zarr; virtual-reference
    ingestion options are stripped so compute never needs the remote source.
    """
    body = LOCAL_TWO_SOURCES.replace(
        "  model:\n    type: gefs\n    cluster: compute\n    kwargs: {files: dummy_model}",
        "  model:\n    type: gefs\n    cluster: compute\n    kwargs: {start_date: '2025-08-01', end_date: '2025-08-02'}\n"
        "    zarr_store: {enabled: true, backend: icechunk, icechunk_url: ./s3refs}",
    )
    config = _write_config(tmp_path, body)
    dag = DAGBuilder(config).build_prep_dag()
    assert dag.nodes["load_model"]["retrieval"] is True
    kwargs = dag.nodes["load_model"]["kwargs"]
    assert "use_icechunk" not in kwargs
    assert "icechunk_url" not in kwargs
    assert "prep_save_model" in dag.nodes
    assert dag.nodes["prep_save_model"]["url"].endswith("model_prep.zarr")


def test_prep_dag_respects_prep_store_dir(tmp_path):
    """Derived save urls honor prep.store_dir."""
    config = _write_config(tmp_path, LOCAL_TWO_SOURCES + "prep:\n  store_dir: ./my_prep\n")
    dag = DAGBuilder(config).build_prep_dag()
    assert dag.nodes["prep_save_obs"]["url"] == "./my_prep/obs_prep.zarr"


# --- T008: manifest lifecycle (FR-003/005, data-model.md PrepManifest) ---


def test_manifest_lifecycle(tmp_path):
    """Manifest transitions incomplete -> complete with provenance."""
    store = tmp_path / "obs.zarr"
    m = PrepManifest.begin(dataset="obs", store_path=str(store), backend="zarr", fingerprint="fp1", requested_dates=["2025-08-01"])
    assert m.status == "incomplete"
    assert m.writer == {"pid": os.getpid(), "host": os.uname().nodename}
    loaded = PrepManifest.load(manifest_path_for(str(store)))
    assert loaded.status == "incomplete"

    m.complete(covered_dates=["2025-08-01"], variables=["o", "m"])
    loaded = PrepManifest.load(manifest_path_for(str(store)))
    assert loaded.status == "complete"
    assert loaded.writer is None
    assert loaded.covered_dates == ["2025-08-01"]
    assert loaded.history  # provenance appended (FR-013)


def test_manifest_complete_requires_coverage(tmp_path):
    """Completing with missing dates raises and keeps status incomplete."""
    store = tmp_path / "obs.zarr"
    m = PrepManifest.begin(dataset="obs", store_path=str(store), backend="zarr", fingerprint="fp1", requested_dates=["2025-08-01", "2025-08-02"])
    with pytest.raises(ValueError, match="coverage"):
        m.complete(covered_dates=["2025-08-01"])
    assert PrepManifest.load(manifest_path_for(str(store))).status == "incomplete"


def test_manifest_stale_writer_resumable(tmp_path):
    """A dead writer's manifest is treated as stale (resumable)."""
    store = tmp_path / "obs.zarr"
    PrepManifest.begin(dataset="obs", store_path=str(store), backend="zarr", fingerprint="fp1", requested_dates=[])
    data = json.loads(manifest_path_for(str(store)).read_text())
    data["writer"] = {"pid": 999999999, "host": "other-host"}
    manifest_path_for(str(store)).write_text(json.dumps(data))
    loaded = PrepManifest.load(manifest_path_for(str(store)))
    assert loaded.writer_is_alive() is False


def test_manifest_live_writer_conflict(tmp_path):
    """A second begin against a live writer raises."""
    store = tmp_path / "obs.zarr"
    PrepManifest.begin(dataset="obs", store_path=str(store), backend="zarr", fingerprint="fp1", requested_dates=[])
    with pytest.raises(RuntimeError, match="another prep run"):
        PrepManifest.begin(dataset="obs", store_path=str(store), backend="zarr", fingerprint="fp1", requested_dates=[])


# --- T009/T010: run_prep end-to-end, idempotency, summary, failures ---


def _patch_load(monkeypatch, fake_load):
    monkeypatch.setattr("mdt.tasks.data.load_data", fake_load)
    monkeypatch.setattr("mdt.dask_engine.load_data", fake_load)


def _call_marker(tmp_path):
    """Cross-process call counter: loads run in Dask worker processes, so an
    in-memory list would stay empty in the test process.
    """
    marker_dir = tmp_path / "load_calls"
    marker_dir.mkdir(exist_ok=True)

    def record(name):
        (marker_dir / f"{name}-{time.monotonic_ns()}").write_text(name)

    def count():
        return len(list(marker_dir.iterdir()))

    def reset():
        for f in marker_dir.iterdir():
            f.unlink()

    return record, count, reset


def test_run_prep_local_end_to_end_and_idempotent(tmp_path, monkeypatch):
    """First prep retrieves; rerun is fully cached with zero reader calls."""
    config = _write_config(tmp_path, LOCAL_TWO_SOURCES)
    monkeypatch.chdir(tmp_path)
    record, count, reset = _call_marker(tmp_path)

    def fake_load(name, dataset_type, kwargs):
        record(name)
        return _fake_dataset()

    _patch_load(monkeypatch, fake_load)

    results = run_prep(config)
    assert {r["dataset"]: r["status"] for r in results} == {"obs": "retrieved", "model": "retrieved"}
    assert count() == 2
    for name in ("obs", "model"):
        store = tmp_path / "zarr_stores" / f"{name}_prep.zarr"
        assert store.is_dir()
        m = PrepManifest.load(manifest_path_for(str(store)))
        assert m.status == "complete"

    # second run: zero retrievals, all cached (SC-002)
    reset()
    t0 = time.monotonic()
    results2 = run_prep(config)
    assert {r["dataset"]: r["status"] for r in results2} == {"obs": "cached", "model": "cached"}
    assert count() == 0
    assert time.monotonic() - t0 < 60


def test_run_prep_force_bypasses_cache(tmp_path, monkeypatch):
    """--force re-retrieves even complete stores."""
    config = _write_config(tmp_path, LOCAL_TWO_SOURCES)
    monkeypatch.chdir(tmp_path)
    record, count, reset = _call_marker(tmp_path)

    def fake_load(name, dataset_type, kwargs):
        record(name)
        return _fake_dataset()

    _patch_load(monkeypatch, fake_load)
    run_prep(config)
    reset()
    results = run_prep(config, force=True)
    assert all(r["status"] == "retrieved" for r in results)
    assert count() == 2


def test_run_prep_failure_reported(tmp_path, monkeypatch):
    """Per-dataset failures are reported without blocking other datasets."""
    config = _write_config(tmp_path, LOCAL_TWO_SOURCES)
    monkeypatch.chdir(tmp_path)

    def fake_load(name, dataset_type, kwargs):
        if name == "model":
            raise ValueError("remote endpoint exploded")
        return _fake_dataset()

    _patch_load(monkeypatch, fake_load)
    results = run_prep(config)
    by_name = {r["dataset"]: r for r in results}
    assert by_name["obs"]["status"] == "retrieved"
    assert by_name["model"]["status"] == "failed"
    assert "remote endpoint exploded" in by_name["model"]["error"]


def test_run_prep_interrupted_store_not_served_complete(tmp_path, monkeypatch):
    """Incomplete manifests trigger re-prep, never served as cached."""
    config = _write_config(tmp_path, LOCAL_TWO_SOURCES)
    monkeypatch.chdir(tmp_path)
    _patch_load(monkeypatch, lambda *a, **k: _fake_dataset())
    run_prep(config)

    # simulate interruption: revert manifest to incomplete with dead writer
    store = tmp_path / "zarr_stores" / "obs_prep.zarr"
    path = manifest_path_for(str(store))
    data = json.loads(path.read_text())
    data["status"] = "incomplete"
    data["writer"] = {"pid": 999999999, "host": "other-host"}
    path.write_text(json.dumps(data))

    record, count, _ = _call_marker(tmp_path)

    def counting_load(name, dataset_type, kwargs):
        record(name)
        return _fake_dataset()

    _patch_load(monkeypatch, counting_load)
    results = run_prep(config)
    by_name = {r["dataset"]: r["status"] for r in results}
    assert by_name["obs"] == "retrieved"  # re-prepped, not served from incomplete store
    assert by_name["model"] == "cached"
    assert count() == 1


def test_check_caches_fails_fast_on_incomplete(tmp_path, monkeypatch):
    """check_caches rejects incomplete stores naming mdt prep."""
    config = _write_config(tmp_path, LOCAL_TWO_SOURCES)
    monkeypatch.chdir(tmp_path)
    _patch_load(monkeypatch, lambda *a, **k: _fake_dataset())
    run_prep(config)

    store = tmp_path / "zarr_stores" / "obs_prep.zarr"
    path = manifest_path_for(str(store))
    data = json.loads(path.read_text())
    data["status"] = "incomplete"
    path.write_text(json.dumps(data))

    dag = DAGBuilder(config).build()
    with pytest.raises(RuntimeError, match=r"obs[\s\S]*mdt prep"):
        check_caches(config, dag)


def test_prep_summary_and_exit_code(tmp_path, monkeypatch, capsys):
    """CLI prints per-dataset lines and the PREP SUMMARY counts."""
    from mdt.cli import main

    cfg_file = tmp_path / "wf.yaml"
    cfg_file.write_text(LOCAL_TWO_SOURCES)
    monkeypatch.chdir(tmp_path)
    _patch_load(monkeypatch, lambda *a, **k: _fake_dataset())
    monkeypatch.setattr("sys.argv", ["mdt", "prep", str(cfg_file)])
    main()
    out = capsys.readouterr().out
    assert "obs: retrieved -> " in out
    assert "PREP SUMMARY: 2 retrieved, 0 cached, 0 failed" in out


def test_prep_cli_exit_1_on_failure(tmp_path, monkeypatch):
    """CLI exits 1 when any dataset fails."""
    from mdt.cli import main

    cfg_file = tmp_path / "wf.yaml"
    cfg_file.write_text(LOCAL_TWO_SOURCES)
    monkeypatch.chdir(tmp_path)

    def fake_load(name, dataset_type, kwargs):
        raise ValueError("boom")

    _patch_load(monkeypatch, fake_load)
    monkeypatch.setattr("sys.argv", ["mdt", "prep", str(cfg_file)])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 1


# --- Feature 002: access-readiness report (FR-027) ---

GATED_FAMILY_SOURCES = """\
data:
  obs:
    type: aeronet
    cluster: compute
    kwargs: {files: dummy_obs}
  gated_obs:
    type: iagos
    family: iagos_probe
    cluster: compute
    kwargs: {dates: ["2026-05-01"]}
execution:
  orchestrator: dask
  clusters:
    compute: {mode: local, workers: 1}
    service: {mode: local, workers: 1}
"""


def _register_probe_family(monkeypatch, state="gated"):
    """Register a synthetic family whose probe returns a fixed state."""
    from mdt import families

    spec = families.FamilySpec(
        name="iagos_probe",
        reader="iagos",
        access="local_files",
        pairing_kind="trajectory",
        readiness_probe=lambda opts: families.Readiness("iagos_probe", state, "files required", "provide files"),
    )
    registry = dict(families._REGISTRY)
    registry["iagos_probe"] = spec
    monkeypatch.setattr(families, "_REGISTRY", registry)
    return spec


def test_readiness_report_states(tmp_path, monkeypatch):
    """Readiness report marks legacy datasets ready and probes families."""
    from mdt.prep import readiness_report

    _register_probe_family(monkeypatch)
    config = _write_config(tmp_path, GATED_FAMILY_SOURCES)
    entries = {e["dataset"]: e for e in readiness_report(config)}
    assert entries["obs"]["state"] == "ready"
    assert entries["gated_obs"]["state"] == "gated"
    assert entries["gated_obs"]["hint"] == "provide files"


def test_prep_fails_fast_on_nonoptional_gated(tmp_path, monkeypatch):
    """Enabled non-optional gated family fails before any retrieval."""
    from mdt.prep import run_prep

    _register_probe_family(monkeypatch)
    config = _write_config(tmp_path, GATED_FAMILY_SOURCES)
    monkeypatch.chdir(tmp_path)
    calls = []
    _patch_load(monkeypatch, lambda *a, **k: calls.append(a) or _fake_dataset())
    with pytest.raises(RuntimeError, match="Access prerequisites unmet"):
        run_prep(config)
    assert not calls  # no retrieval attempted
    assert (tmp_path / "zarr_stores" / "readiness.json").exists()


def test_prep_optional_gated_excluded(tmp_path, monkeypatch):
    """optional: true gated families are excluded with a reported reason."""
    from mdt.prep import run_prep

    _register_probe_family(monkeypatch)
    body = GATED_FAMILY_SOURCES.replace("    family: iagos_probe\n", "    family: iagos_probe\n    optional: true\n")
    config = _write_config(tmp_path, body)
    monkeypatch.chdir(tmp_path)
    _patch_load(monkeypatch, lambda *a, **k: _fake_dataset())
    results = run_prep(config)
    by_name = {r["dataset"]: r for r in results}
    assert by_name["gated_obs"]["status"] == "gated"
    assert by_name["gated_obs"]["reason"] == "files required"
    assert by_name["obs"]["status"] == "retrieved"


def test_readiness_json_written(tmp_path, monkeypatch):
    """readiness.json carries generated_at and per-family entries."""
    from mdt.prep import run_prep

    _register_probe_family(monkeypatch, state="ready")
    config = _write_config(tmp_path, GATED_FAMILY_SOURCES + "prep:\n  store_dir: ./stores\n")
    monkeypatch.chdir(tmp_path)
    _patch_load(monkeypatch, lambda *a, **k: _fake_dataset())
    run_prep(config)
    payload = json.loads((tmp_path / "stores" / "readiness.json").read_text())
    assert "generated_at" in payload
    assert {e["dataset"] for e in payload["families"]} == {"obs", "gated_obs"}
