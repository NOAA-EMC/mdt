"""Expand a verification workflow into independent forecast lead streams."""

from pathlib import Path

import networkx as nx


def _lead_path(path: str, suffix: str) -> str:
    stripped = path.rstrip("/")
    parent, separator, filename = stripped.rpartition("/")
    name = Path(filename)
    return f"{parent}{separator}{name.stem}{suffix}{name.suffix}{path[len(stripped) :]}"


def _output_key(path: str) -> str:
    if "://" in path:
        scheme, location = path.split("://", 1)
        if scheme != "file":
            return f"{scheme}://{location.rstrip('/')}"
        path = location
    return str(Path(path).expanduser().resolve())


def expand_forecast_leads(dag: nx.DiGraph) -> nx.DiGraph:
    """Clone configured pairings and their consumers by lead, sharing loads."""
    if not any("forecast_leads" in attrs for _, attrs in dag.nodes(data=True)):
        return dag

    expanded: nx.DiGraph[str] = nx.DiGraph()
    expanded.graph.update(dag.graph)
    clones: dict[str, dict[int, str]] = {}
    output_paths: dict[str, tuple[str, bool]] = {}

    for node in nx.topological_sort(dag):
        attrs = dag.nodes[node]
        parents = list(dag.predecessors(node))
        scoped_parents = [parent for parent in parents if clones[parent]]
        leads = attrs.get("forecast_leads")
        if scoped_parents:
            if len(scoped_parents) != len(parents):
                raise ValueError(f"Task {node!r} has mixed lead-scoped and unscoped predecessors.")
            if leads is None:
                leads = tuple(clones[scoped_parents[0]])
            if any(clones[parent].keys() != set(leads) for parent in scoped_parents):
                raise ValueError(f"Task {node!r} has predecessors with different forecast lead sets.")
        clones[node] = {}

        for lead in leads if leads is not None else (None,):
            suffix = f"__lead-{lead}s" if lead is not None else ""
            new_id = f"{node}{suffix}"
            node_attrs = dict(attrs)
            if lead is not None:
                if new_id in dag or new_id in expanded:
                    raise ValueError(f"Forecast lead task ID collision at {new_id!r}.")
                clones[node][lead] = new_id
                node_attrs.pop("forecast_leads", None)
                node_attrs["forecast_lead"] = lead

            output = None
            task_type = attrs.get("task_type")
            if task_type in {"generate_plot", "compute_statistics"}:
                kwargs = dict(attrs.get("kwargs") or {})
                default = f"{attrs['name']}.png" if task_type == "generate_plot" else None
                output = kwargs.get("savename", default)
                if lead is not None and output:
                    output = _lead_path(output, suffix)
                    kwargs["savename"] = output
                    node_attrs["kwargs"] = kwargs
            elif task_type == "save_data":
                output = attrs.get("url")
                if lead is not None and output:
                    output = _lead_path(output, suffix)
                    node_attrs["url"] = output

            if output:
                key = _output_key(output)
                previous = output_paths.get(key)
                if previous and (previous[1] or lead is not None):
                    raise ValueError(f"Forecast lead output collision between {previous[0]!r} and {new_id!r} at {output!r}.")
                output_paths[key] = (new_id, lead is not None)

            expanded.add_node(new_id, **node_attrs)
            for parent in parents:
                parent_id = clones[parent][lead] if lead is not None and clones[parent] else parent
                expanded.add_edge(parent_id, new_id, **dag.edges[parent, node])

    return expanded
