import logging
from typing import TYPE_CHECKING, Any

import networkx as nx

from mdt.forecast_graph import expand_forecast_leads

if TYPE_CHECKING:
    from mdt.config import ConfigParser

logger = logging.getLogger(__name__)


class DAGBuilder:
    """Builds a NetworkX Directed Acyclic Graph based on MDT configuration."""

    def __init__(self, config: "ConfigParser"):
        self.config = config
        self.graph: nx.DiGraph = nx.DiGraph()
        self.errors: list[str] = []

    def _record_error(self, path: str, message: str) -> None:
        self.errors.append(f"{path}: {message}")

    def build(self) -> nx.DiGraph:
        """
        Constructs and validates the dependency graph.

        Returns
        -------
        networkx.DiGraph
            The fully constructed Directed Acyclic Graph representing the
            execution workflow.

        Raises
        ------
        ValueError
            If the generated graph contains cycles and is not a valid DAG.
        """
        logger.info("Building task graph...")
        self.graph = nx.DiGraph()
        self.errors = []
        self._add_data_nodes()
        self._add_pairing_nodes()
        self._add_combine_nodes()
        self._add_reduction_nodes()
        self._add_statistics_nodes()
        self._add_plotting_nodes()
        self._add_save_nodes()

        if self.errors:
            details = "\n".join(f"- {error}" for error in self.errors)
            raise ValueError(f"Workflow configuration is invalid:\n{details}")

        # Validate that the graph is indeed a DAG
        if not nx.is_directed_acyclic_graph(self.graph):
            raise ValueError("The generated task graph contains cycles and is not a valid DAG.")

        self.graph = expand_forecast_leads(self.graph)
        logger.info(f"Built task graph with {self.graph.number_of_nodes()} nodes and {self.graph.number_of_edges()} edges.")
        return self.graph

    def _add_data_nodes(self) -> None:
        """Adds nodes for loading data (from monetio)."""
        data_cfg = self.config.data
        if not data_cfg:
            logger.warning("No 'data' section found in configuration.")
            return

        # Data retrieval typically requires external internet access.
        # Compute nodes on HPC environments (e.g. NOAA RDHPCS) typically block this.
        # Therefore, data tasks should default to a 'service' cluster representing the service node.
        default_cluster = "service"

        for name, details in data_cfg.items():
            node_id = f"load_{name}"

            # FR-024 substitute: this dataset aliases another dataset's load
            # (e.g. ceres_local -> merra2 radiation). No separate load node is
            # created (one load per physical dataset); pairing references to
            # this name resolve to the target's load node in _find_node, and
            # outputs record reference_role='substitute'.
            substitute = details.get("substitute") or (details.get("options") or {}).get("substitute")
            if substitute and not (details.get("kwargs") or {}).get("files") and not (details.get("options") or {}).get("files"):
                self._substitute_aliases = getattr(self, "_substitute_aliases", {})
                self._substitute_aliases[name] = str(substitute)
                logger.info("Dataset '%s' aliases substitute load '%s' (reference_role=substitute).", name, substitute)
                continue

            # Type specifies the reader to use from monetio.readers
            dataset_type = details.get("type")
            if not dataset_type:
                self._record_error(f"data.{name}.type", "required non-empty reader type is missing")
                continue

            # Family registry (feature 002): declared families contribute
            # reader defaults and option translation; explicit kwargs win.
            from mdt.families import family_for_dataset, translate_options

            spec = family_for_dataset(details)
            if spec is not None:
                kwargs: dict[str, Any] = translate_options(spec, details)
                # load_data pops this before calling the reader and applies
                # the family's unit/alias/derivation conventions post-load.
                kwargs["family"] = spec.name
            else:
                kwargs = dict(details.get("kwargs") or {})
            if "use_kerchunk" in details:
                kwargs["use_kerchunk"] = details.get("use_kerchunk")
            if "kerchunk_file" in details:
                kwargs["kerchunk_file"] = details.get("kerchunk_file")

            zarr_store = details.get("zarr_store", {})
            if zarr_store.get("enabled", False):
                backend = zarr_store.get("backend", "kerchunk_json")
                if backend == "icechunk":
                    kwargs["use_icechunk"] = True
                    icechunk_url = zarr_store.get("icechunk_url") or zarr_store.get("icechunk_repo")
                    if icechunk_url:
                        kwargs["icechunk_url"] = icechunk_url
                else:
                    kwargs["use_virtualizarr"] = True
                    kwargs["virtualizarr_backend"] = backend
                    kwargs["store_path"] = zarr_store.get("store_path", f"./zarr_stores/{name}/")

                # Pass through robustness parameters if present
                for param in ["max_scan_attempts", "network_timeout", "max_concurrent_requests"]:
                    if param in zarr_store:
                        kwargs[param] = zarr_store[param]

                # Support loading existing Zarr/Icechunk stores
                if zarr_store.get("existing", False):
                    kwargs["existing_zarr"] = True

                if "zarr_kwargs" in zarr_store:
                    kwargs["zarr_kwargs"] = zarr_store["zarr_kwargs"]

            # Support explicit bypass / existing flags at the data source level
            if details.get("existing", False) or details.get("bypass_load", False):
                kwargs["existing_zarr"] = True

            target_cluster = details.get("cluster", default_cluster)
            # Retrieval (remote downloads / GRIB scans) stays on the service
            # cluster (e.g. HPC DTNs); loads served from an existing local
            # cache go to the default compute cluster so downstream tasks run
            # where the data is read. Explicit per-task `cluster` wins.
            retrieval = not (
                kwargs.get("existing_zarr", False)
                or details.get("existing", False)
                or details.get("bypass_load", False)
                or kwargs.get("files")
                or kwargs.get("forecast_manifest")
                or self._cache_covers_request(kwargs)
            )
            logger.debug(f"Adding data node: {node_id} (type={dataset_type}, cluster={target_cluster}, retrieval={retrieval})")
            self.graph.add_node(
                node_id,
                task_type="load_data",
                name=name,
                dataset_type=dataset_type,
                cluster=target_cluster,
                cluster_explicit="cluster" in details,
                retrieval=retrieval,
                kwargs=kwargs,
            )

    def _cache_covers_request(self, kwargs: dict[str, Any]) -> bool:
        """Whether an existing local cache likely covers the requested dates.

        Mirrors the runtime auto-detection in ``mdt.tasks.data.load_data`` so
        the DAG can route cached loads to compute nodes instead of the
        retrieval (service/DTN) cluster. Conservative: any doubt means
        retrieval. Only the cheap existence/date checks run here; the runtime
        pre-check still validates before actually bypassing retrieval.
        """
        import numpy as np
        import pandas as pd
        import xarray as xr

        requested = kwargs.get("dates") or kwargs.get("date")
        if requested is None and "start_date" in kwargs and "end_date" in kwargs:
            requested = pd.date_range(kwargs["start_date"], kwargs["end_date"], freq="D").strftime("%Y-%m-%d").tolist()
        if not requested:
            return False
        if isinstance(requested, str):
            requested = [requested]
        try:
            requested_dates = {pd.to_datetime(d).date() for d in requested}
        except Exception:
            return False

        icechunk_url = kwargs.get("icechunk_url") or kwargs.get("icechunk_repo") if kwargs.get("use_icechunk") else None
        try:
            if icechunk_url and not str(icechunk_url).startswith("s3://"):
                from pathlib import Path

                if not (Path(icechunk_url) / "repo").exists():
                    return False
                import icechunk

                storage = icechunk.local_filesystem_storage(icechunk_url)
                repo = icechunk.Repository.open(storage)
                session = repo.readonly_session(branch="main")
                ds = xr.open_zarr(session.store, consolidated=False)
            elif not kwargs.get("use_icechunk"):
                from pathlib import Path

                store_path = kwargs.get("store_path")
                if not store_path:
                    return False
                path = Path(store_path)
                if not ((path / "zarr.json").exists() or (path / ".zgroup").exists()):
                    return False
                ds = xr.open_zarr(store_path)
            else:
                return False
        except Exception as e:
            logger.debug("Cache pre-check failed during DAG build: %s", e)
            return False

        try:
            time_coord = next(
                (c for c in ("time", "valid_time", "dates", "date", "valid_date", "reference_time") if c in ds.coords or c in ds.dims),
                next((c for c in ds.coords if "time" in str(c).lower() or "date" in str(c).lower()), None),
            )
            if time_coord is None:
                return False
            values = ds[time_coord].values
            if not isinstance(values, (list, tuple, np.ndarray, pd.DatetimeIndex)):
                values = [values]
            store_dates = set()
            for t in values:
                try:
                    store_dates.add(pd.to_datetime(t).date())
                except Exception as e:
                    logger.debug("Skipping unparseable store time value %r: %s", t, e)
                    continue
            return bool(store_dates) and requested_dates <= store_dates
        except Exception:
            return False
        finally:
            try:
                ds.close()
            except Exception as e:
                logger.debug("Ignored error closing cache pre-check dataset: %s", e)

    def build_prep_dag(self) -> nx.DiGraph:
        """Build the prep-stage graph: load nodes + derived store-save nodes only.

        Feature 001-prep-fixed-allocation (FR-002, data-model.md PrepDAG).
        Storage policy:
        - REMOTE sources (retrieval=True) are downloaded and materialized as
          real local zarr data (``<prep.store_dir>/{name}_prep.zarr``) so the
          compute stage never needs the original remote source. Any
          virtual-reference ingestion options are stripped from the load.
        - LOCAL sources (files already on shared storage) may keep a
          configured icechunk store of virtual references (no data copy);
          without one they are persisted to a derived zarr save.
        Analysis stages (pairing/combine/statistics/plots/reductions) never
        appear in this graph.
        """
        full = self.build()
        prep: nx.DiGraph = nx.DiGraph()
        store_dir = (self.config.config.get("prep") or {}).get("store_dir", "./zarr_stores")
        for node_id, attrs in full.nodes(data=True):
            if attrs.get("task_type") != "load_data":
                continue
            attrs = dict(attrs)
            zarr_store = self.config.data[attrs["name"]].get("zarr_store") or {}
            if attrs.get("retrieval", True):
                # Remote data: strip virtual-reference ingestion so the load
                # downloads actual data, then materialize it to local zarr.
                kwargs = dict(attrs.get("kwargs") or {})
                for key in ("use_icechunk", "use_virtualizarr", "virtualizarr_backend", "icechunk_url", "icechunk_repo", "store_path"):
                    kwargs.pop(key, None)
                kwargs.pop("existing_zarr", None)
                attrs["kwargs"] = kwargs
                prep.add_node(node_id, **attrs)
            else:
                prep.add_node(node_id, **attrs)
                if zarr_store.get("enabled"):
                    continue  # local files: store of virtual references written inside load_data
            save_id = f"prep_save_{attrs['name']}"
            prep.add_node(
                save_id,
                task_type="save_data",
                name=attrs["name"],
                backend="zarr",
                url=f"{store_dir}/{attrs['name']}_prep.zarr",
                cluster=attrs.get("cluster"),
                cluster_explicit=attrs.get("cluster_explicit", False),
                kwargs={},
            )
            prep.add_edge(node_id, save_id)
        logger.info("Built prep task graph with %d nodes (loads + derived saves only).", prep.number_of_nodes())
        return prep

    def _find_node(self, name: str) -> str | None:
        """
        Attempts to resolve a logical name into a node ID in the graph.

        Searches for prefixes: plot_, stats_, combine_, pair_, load_.
        Prioritizes more processed nodes (plots/stats) over raw sources.

        Parameters
        ----------
        name : str
            The logical name of the task/dataset to resolve.

        Returns
        -------
        str or None
            The node ID if found, else None.
        """
        # FR-024: substitute aliases resolve to the target dataset's node.
        aliases = getattr(self, "_substitute_aliases", {})
        if name in aliases:
            return self._find_node(aliases[name])
        # Search in reverse order to prioritize downstream/processed nodes
        prefixes = ["plot", "stats", "combine", "pair", "reduction", "save", "load"]
        for p in prefixes:
            node_id = f"{p}_{name}"
            if node_id in self.graph:
                logger.debug(f"Resolved name '{name}' to node ID '{node_id}' using prefix '{p}_'")
                return node_id
        logger.warning(f"Failed to resolve name '{name}' to any node ID in the graph.")
        return None

    def _add_pairing_nodes(self) -> None:
        """Adds nodes for pairing datasets together (from monet)."""
        pairing_cfg = self.config.pairing
        if not pairing_cfg:
            return

        default_cluster = self.config.execution.get("default_cluster", "compute")

        for name, details in pairing_cfg.items():
            node_id = f"pair_{name}"
            sources = details.get("sources", [details.get("source")])
            target = details.get("target")

            if not sources or not sources[0] or not target:
                if not sources or not sources[0]:
                    self._record_error(f"pairing.{name}.sources", "at least one dataset reference is required")
                if not target:
                    self._record_error(f"pairing.{name}.target", "required dataset reference is missing")
                continue

            target_node = self._find_node(target)
            # FR-024: substitute references resolve to the target dataset so
            # engine predecessor matching (by node name) works; provenance
            # keeps the configured alias via target_name/reference_source.
            aliases = getattr(self, "_substitute_aliases", {})
            resolved_target = aliases.get(str(target), target)
            resolved_sources = [aliases.get(str(s), s) for s in sources]
            source_nodes = []
            for index, source in enumerate(resolved_sources):
                source_node = self._find_node(source)
                if source_node:
                    source_nodes.append(source_node)
                else:
                    self._record_error(f"pairing.{name}.sources[{index}]", f"reference '{source}' does not resolve to a task")
            if not target_node:
                self._record_error(f"pairing.{name}.target", f"reference '{target}' does not resolve to a task")
            if not source_nodes or not target_node:
                continue

            target_cluster = details.get("cluster", default_cluster)
            logger.debug(f"Adding pairing node: {node_id} (sources={source_nodes}, target={target_node}, cluster={target_cluster})")
            mask = details.get("mask")
            node_attrs = {
                "task_type": "pair_data",
                "name": name,
                "method": details.get("method", "interpolate"),
                "cluster": target_cluster,
                "kwargs": dict(details.get("kwargs") or {}),
                "source_names": list(resolved_sources),
                "target_name": resolved_target,
                "model_dim": details.get("model_dim", "model"),
            }
            if "forecast_leads" in details:
                node_attrs["forecast_leads"] = self.config.forecast_leads[name]
            if mask:
                node_attrs["mask"] = mask
            # FR-024: pairing against a substitute reference records the role
            # so stats/figures/provenance label it (never presented as CERES).
            aliases = getattr(self, "_substitute_aliases", {})
            if str(target) in aliases:
                node_attrs["reference_role"] = "substitute"
                node_attrs["reference_source"] = aliases[str(target)]
            self.graph.add_node(node_id, **node_attrs)

            for source_node in source_nodes:
                self.graph.add_edge(source_node, node_id)
            logger.debug(f"Adding edge: {target_node} -> {node_id}")
            self.graph.add_edge(target_node, node_id)

    def _add_combine_nodes(self) -> None:
        """Adds nodes for combining multiple paired datasets."""
        combine_cfg = self.config.combine
        if not combine_cfg:
            return

        default_cluster = self.config.execution.get("default_cluster", "compute")

        for name, details in combine_cfg.items():
            node_id = f"combine_{name}"
            sources = details.get("sources", [])
            dim = details.get("dim", "model")

            if not sources:
                self._record_error(f"combine.{name}.sources", "at least one source reference is required")
                continue

            # Check if all sources exist
            valid_sources = []
            for source_index, source in enumerate(sources):
                source_node_id = self._find_node(source)
                if source_node_id:
                    valid_sources.append(source_node_id)
                else:
                    self._record_error(
                        f"combine.{name}.sources[{source_index}]",
                        f"reference '{source}' does not resolve to a task",
                    )

            if not valid_sources:
                continue

            target_cluster = details.get("cluster", default_cluster)
            logger.debug(f"Adding combine node: {node_id} (sources={valid_sources}, cluster={target_cluster})")
            self.graph.add_node(
                node_id,
                task_type="combine_paired_data",
                name=name,
                sources=sources,  # List of original names, Engine uses this to look them up
                dim=dim,
                cluster=target_cluster,
                kwargs=dict(details.get("kwargs") or {}),
            )

            for pair_node_id in valid_sources:
                logger.debug(f"Adding edge: {pair_node_id} -> {node_id}")
                self.graph.add_edge(pair_node_id, node_id)

    def _add_statistics_nodes(self) -> None:
        """Adds nodes for computing statistics on paired data (from monet-stats)."""
        stats_cfg = self.config.statistics
        if not stats_cfg:
            return

        default_cluster = self.config.execution.get("default_cluster", "compute")

        for name, details in stats_cfg.items():
            node_id = f"stats_{name}"
            input_data = details.get("input")

            if not input_data:
                self._record_error(f"statistics.{name}.input", "required task reference is missing")
                continue

            target_parent = self._find_node(input_data)

            if not target_parent:
                self._record_error(f"statistics.{name}.input", f"reference '{input_data}' does not resolve to a task")
                continue

            target_cluster = details.get("cluster", default_cluster)
            kwargs = dict(details.get("kwargs") or {})
            # Feature 002: region options may sit at task level (preferred) or
            # inside kwargs (legacy). MONET resolves names -> region lists.
            for key in ("regions", "region_mask"):
                if key in details and key not in kwargs:
                    kwargs[key] = details[key]
            regions = kwargs.get("regions") if kwargs else None

            logger.debug(f"Adding statistics node: {node_id} (input={target_parent}, cluster={target_cluster})")
            node_attrs: dict[str, Any] = {
                "task_type": "compute_statistics",
                "name": name,
                "metrics": details.get("metrics", []),
                "cluster": target_cluster,
                "kwargs": kwargs,
            }
            if regions:
                # Keep "all" as a string for MONET to expand; only copy lists.
                node_attrs["regions"] = list(regions) if isinstance(regions, (list, tuple)) else regions
            self.graph.add_node(node_id, **node_attrs)

            logger.debug(f"Adding edge: {target_parent} -> {node_id}")
            self.graph.add_edge(target_parent, node_id)

    def _add_plotting_nodes(self) -> None:
        """Adds nodes for plotting data or statistics (from monet-plots)."""
        plots_cfg = self.config.plots
        if not plots_cfg:
            return

        default_cluster = self.config.execution.get("default_cluster", "compute")

        for name, details in plots_cfg.items():
            node_id = f"plot_{name}"
            input_data = details.get("input")

            if not input_data:
                self._record_error(f"plots.{name}.input", "required task reference is missing")
                continue

            # Multi-input figures (a scorecard over several statistics tasks)
            # list their references; every reference becomes an edge and the
            # executor hands the plot a name-keyed mapping.
            references = list(input_data) if isinstance(input_data, (list, tuple)) else [input_data]
            target_parents: list[str] = []
            unresolved = False
            for reference in references:
                parent = self._find_node(reference)
                if not parent:
                    self._record_error(f"plots.{name}.input", f"reference '{reference}' does not resolve to a task")
                    unresolved = True
                    continue
                target_parents.append(str(parent))
            if unresolved or not target_parents:
                continue

            target_cluster = details.get("cluster", default_cluster)
            kwargs = dict(details.get("kwargs") or {})
            # Feature 002: region options may sit at task level (preferred) or
            # inside kwargs (legacy). MONET resolves names -> region lists.
            for key in ("regions", "region_mask"):
                if key in details and key not in kwargs:
                    kwargs[key] = details[key]
            regions = kwargs.get("regions") if kwargs else None

            logger.debug(f"Adding plotting node: {node_id} (input={target_parents}, cluster={target_cluster})")
            node_attrs: dict[str, Any] = {
                "task_type": "generate_plot",
                "name": name,
                "plot_type": details.get("type", "spatial"),
                "cluster": target_cluster,
                "kwargs": kwargs,
            }
            if regions:
                # Keep "all" as a string for MONET to expand; only copy lists.
                node_attrs["regions"] = list(regions) if isinstance(regions, (list, tuple)) else regions
            if len(target_parents) > 1:
                node_attrs["input_names"] = [str(reference) for reference in references]
            self.graph.add_node(node_id, **node_attrs)

            for parent in target_parents:
                logger.debug(f"Adding edge: {parent} -> {node_id}")
                self.graph.add_edge(parent, node_id)

    def _add_reduction_nodes(self) -> None:
        """Adds nodes for calculating data reductions (e.g. mean along dimensions)."""
        reduction_cfg = getattr(self.config, "reductions", {})
        if not reduction_cfg:
            return

        default_cluster = self.config.execution.get("default_cluster", "compute")

        for name, details in reduction_cfg.items():
            node_id = f"reduction_{name}"
            input_data = details.get("input")

            if not input_data:
                self._record_error(f"reductions.{name}.input", "required task reference is missing")
                continue

            target_parent = self._find_node(input_data)

            if not target_parent:
                self._record_error(f"reductions.{name}.input", f"reference '{input_data}' does not resolve to a task")
                continue

            target_cluster = details.get("cluster", default_cluster)
            method = details.get("method", "mean")
            dim = details.get("dim")
            force_weighted = details.get("force_weighted", False)
            kwargs = dict(details.get("kwargs") or {})

            logger.debug(f"Adding reduction node: {node_id} (input={target_parent}, cluster={target_cluster})")
            self.graph.add_node(
                node_id,
                task_type="calculate_reduction",
                name=name,
                method=method,
                dim=dim,
                force_weighted=force_weighted,
                cluster=target_cluster,
                kwargs=kwargs,
            )

            logger.debug(f"Adding edge: {target_parent} -> {node_id}")
            self.graph.add_edge(target_parent, node_id)

    def _add_save_nodes(self) -> None:
        """Adds nodes for saving/writing datasets to Zarr or Icechunk."""
        save_cfg = getattr(self.config, "save", {})
        if not save_cfg:
            return

        default_cluster = self.config.execution.get("default_cluster", "compute")

        for name, details in save_cfg.items():
            node_id = f"save_{name}"
            input_data = details.get("input")

            if not input_data:
                self._record_error(f"save.{name}.input", "required task reference is missing")
                continue

            target_parent = self._find_node(input_data)

            if not target_parent:
                self._record_error(f"save.{name}.input", f"reference '{input_data}' does not resolve to a task")
                continue

            target_cluster = details.get("cluster", default_cluster)
            backend = details.get("backend")
            url = details.get("url")
            kwargs = dict(details.get("kwargs") or {})

            logger.debug(f"Adding save node: {node_id} (input={target_parent}, cluster={target_cluster})")
            self.graph.add_node(
                node_id,
                task_type="save_data",
                name=name,
                backend=backend,
                url=url,
                cluster=target_cluster,
                kwargs=kwargs,
            )

            logger.debug(f"Adding edge: {target_parent} -> {node_id}")
            self.graph.add_edge(target_parent, node_id)
