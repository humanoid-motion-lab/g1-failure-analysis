"""Export already-defined joint graphs. Relationship estimation is a later phase."""

import csv

import networkx as nx
from jsonschema import ValidationError

from g1_failure.validation import validate

NODE_COLUMNS = ("Id", "Label", "body_region", "mean_abs_error", "valid_episodes")
EDGE_COLUMNS = (
    "Source",
    "Target",
    "Type",
    "Weight",
    "signed_corr",
    "lag_ms",
    "n_episodes",
    "graph_kind",
    "action_id",
    "phase",
    "signed_delta",
)


def write_csv(path, columns, rows):
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def export_graph(record, directory):
    validate("joint-graph", record)
    if (record["provenance"] == "synthetic") != (record["data_category"] == "SYNTHETIC_FIXTURE"):
        raise ValidationError("Synthetic graph provenance and category must agree")
    if record["graph_kind"] == "LAGGED" and not record["directed"]:
        raise ValidationError("LAGGED graphs require direction")
    if record["graph_kind"] == "DYNAMIC" and record["window_id"] is None:
        raise ValidationError("DYNAMIC graphs require a window identifier")

    graph = (
        nx.DiGraph(name=record["graph_id"])
        if record["directed"]
        else nx.Graph(name=record["graph_id"])
    )
    for node in record["nodes"]:
        node_id = node["Id"]
        if node_id in graph:
            raise ValidationError(f"Duplicate node: {node_id}")
        attributes = {
            key: value for key, value in node.items() if key != "Id" and value is not None
        }
        attributes["label"] = attributes.pop("Label")
        graph.add_node(node_id, **attributes, data_category=record["data_category"])

    expected_type = "Directed" if record["directed"] else "Undirected"
    for edge in record["edges"]:
        source, target = edge["Source"], edge["Target"]
        if source not in graph or target not in graph or source == target:
            raise ValidationError(f"Invalid edge endpoints: {source}, {target}")
        if graph.has_edge(source, target):
            raise ValidationError(f"Duplicate edge: {source}, {target}")
        if edge["Type"] != expected_type:
            raise ValidationError("Edge direction differs from graph direction")
        if any(edge[key] != record[key] for key in ("graph_kind", "action_id", "phase")):
            raise ValidationError("Edge metadata differs from graph metadata")
        attributes = {
            key: value
            for key, value in edge.items()
            if key not in {"Source", "Target", "Type", "Weight"} and value is not None
        }
        graph.add_edge(source, target, weight=edge["Weight"], **attributes)

    paths = [directory / name for name in ("nodes.csv", "edges.csv", "graph.gexf")]
    write_csv(paths[0], NODE_COLUMNS, record["nodes"])
    write_csv(paths[1], EDGE_COLUMNS, record["edges"])
    with paths[2].open("xb") as handle:
        nx.write_gexf(graph, handle)
    return paths
