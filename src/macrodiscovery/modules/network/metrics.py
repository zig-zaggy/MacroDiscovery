"""Network metrics computed from the trade graph.

These are the quantities that make a country's *position* a first-class
variable rather than something each analysis recomputes privately: centrality,
community membership, concentration, and trade openness.

Every metric here records the relation kind and year it came from, because a
derived indicator that forgets its inputs cannot be checked for circularity --
and "trade centrality predicts trade volume" is not a discovery.

See `docs/specs/knowledge-graph.md` section 6.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import networkx as nx
import numpy as np
import pandas as pd


@dataclass(frozen=True, slots=True)
class MetricSpec:
    """One network metric: what it is, and what it means economically."""

    key: str
    label: str
    dimension: str
    interpretation: str
    weighted: bool = True


# The metric set. Deliberately small: each has a defensible economic reading,
# and a metric nobody can interpret has no place in a framework whose first
# principle is interpretability.
METRICS: tuple[MetricSpec, ...] = (
    MetricSpec(
        "out_strength", "Total exports (network out-strength)", "currency",
        "Sum of outgoing flows. The country's total export value.",
    ),
    MetricSpec(
        "in_strength", "Total imports (network in-strength)", "currency",
        "Sum of incoming flows. The country's total import value.",
    ),
    MetricSpec(
        "out_degree", "Number of export destinations", "count",
        "How many distinct partners a country sells to; reach, not volume.",
        weighted=False,
    ),
    MetricSpec(
        "in_degree", "Number of import origins", "count",
        "How many distinct partners a country buys from.",
        weighted=False,
    ),
    MetricSpec(
        "eigenvector", "Eigenvector centrality in trade", "index",
        "Trading heavily with countries that themselves trade heavily. "
        "Distinguishes a hub from a country with many small partners.",
    ),
    MetricSpec(
        "betweenness", "Betweenness centrality in trade", "index",
        "How often a country lies on the shortest path between others. "
        "High values mark intermediaries and transhipment points.",
    ),
    MetricSpec(
        "pagerank", "PageRank in trade", "index",
        "Importance weighted by the importance of trading partners, robust to "
        "the dead-ends that break eigenvector centrality on sparse graphs.",
    ),
    MetricSpec(
        "export_concentration", "Export partner concentration (HHI)", "index",
        "Herfindahl index over export destinations. 1 means a single partner "
        "takes everything; low values mean a diversified customer base. This "
        "is the exposure measure a shock propagates through.",
    ),
    MetricSpec(
        "import_concentration", "Import partner concentration (HHI)", "index",
        "Herfindahl index over import origins. High values mark supply "
        "dependence on few countries.",
    ),
    MetricSpec(
        "clustering", "Local clustering coefficient", "index",
        "Whether a country's partners also trade with each other: a measure of "
        "how embedded it is in a tightly-knit bloc.",
        weighted=False,
    ),
)

METRIC_BY_KEY: Mapping[str, MetricSpec] = {m.key: m for m in METRICS}


def build_graph(adjacency: pd.DataFrame, *, min_value: float = 0.0) -> nx.DiGraph:
    """Build a directed weighted graph from a source x target matrix.

    Zero entries are absent edges, not edges of weight zero -- the distinction
    matters for degree, clustering and shortest paths, all of which would be
    wrong if every non-trading pair counted as connected.
    """
    graph = nx.DiGraph()
    graph.add_nodes_from(sorted(set(adjacency.index) | set(adjacency.columns)))
    stacked = adjacency.stack()
    for (source, target), value in stacked.items():
        if source == target or not np.isfinite(value) or value <= min_value:
            continue
        graph.add_edge(str(source), str(target), weight=float(value))
    return graph


def _herfindahl(weights: list[float]) -> float:
    """Concentration of a set of flows, in [0, 1].

    Returns NaN rather than 0 for a country with no flows: "no trade" and
    "perfectly diversified trade" are opposite states, and returning 0 would
    make an isolated country look maximally diversified.
    """
    total = sum(weights)
    if total <= 0:
        return float("nan")
    return float(sum((w / total) ** 2 for w in weights))


def compute_metrics(graph: nx.DiGraph) -> pd.DataFrame:
    """Every metric, one row per node.

    Metrics that cannot be computed yield NaN rather than a filled default:
    an absent measurement must not be mistaken for a measured zero.
    """
    if graph.number_of_nodes() == 0:
        return pd.DataFrame(columns=[m.key for m in METRICS])

    nodes = sorted(graph.nodes())
    out: dict[str, dict[str, float]] = {n: {} for n in nodes}

    for n in nodes:
        out_edges = [d["weight"] for _, _, d in graph.out_edges(n, data=True)]
        in_edges = [d["weight"] for _, _, d in graph.in_edges(n, data=True)]
        out[n]["out_strength"] = float(sum(out_edges)) if out_edges else float("nan")
        out[n]["in_strength"] = float(sum(in_edges)) if in_edges else float("nan")
        # NaN, not zero, for the same reason as strength: a country with no
        # out-edges here was never ingested as a reporter. "We did not measure
        # its exports" and "it exports to nobody" are different claims, and a
        # zero would smuggle in the second.
        out[n]["out_degree"] = float(len(out_edges)) if out_edges else float("nan")
        out[n]["in_degree"] = float(len(in_edges)) if in_edges else float("nan")
        out[n]["export_concentration"] = _herfindahl(out_edges)
        out[n]["import_concentration"] = _herfindahl(in_edges)

    # Eigenvector centrality is undefined on a disconnected graph -- networkx
    # refuses rather than returning something arbitrary, which is the right
    # call. Trade networks are disconnected: 45 of 209 countries have no
    # recorded exports because they were never ingested as reporters.
    #
    # Computing it on the largest connected component and leaving the rest NaN
    # is the honest reading: the metric is well-defined where the component is,
    # and undefined outside it. Substituting zeros would rank an unmeasured
    # country alongside a genuinely peripheral one.
    # It must be the STRONGLY connected component, not the weakly connected
    # one: the trade graph is weakly connected but not strongly, because 45 of
    # 209 countries have no outgoing edges (they were never ingested as
    # reporters). networkx tests strong connectivity and refuses otherwise,
    # which is the right call -- the eigenvector is not unique on a graph with
    # sinks.
    #
    # Countries outside the component stay NaN rather than 0: "not measurable
    # here" and "peripheral" are different states, and zeroing would rank an
    # unmeasured country alongside a genuinely marginal one.
    eig: dict[str, float] = {}
    components = sorted(nx.strongly_connected_components(graph), key=len, reverse=True)
    if components and len(components[0]) > 2:
        try:
            eig = nx.eigenvector_centrality_numpy(
                graph.subgraph(components[0]), weight="weight"
            )
        except Exception:  # noqa: BLE001 - degenerate spectra stay NaN
            eig = {}
    pagerank = nx.pagerank(graph, weight="weight")

    # Betweenness on a weighted graph treats weight as DISTANCE, but trade
    # value is proximity: a large flow means countries are closely linked, not
    # far apart. Inverting is what makes the result mean what its name implies.
    inverted = nx.DiGraph()
    inverted.add_nodes_from(graph.nodes())
    for u, v, d in graph.edges(data=True):
        w = d["weight"]
        if w > 0:
            inverted.add_edge(u, v, distance=1.0 / w)
    betweenness = nx.betweenness_centrality(inverted, weight="distance", normalized=True)

    undirected = graph.to_undirected()
    clustering = nx.clustering(undirected)

    for n in nodes:
        out[n]["eigenvector"] = float(eig.get(n, float("nan")))
        out[n]["pagerank"] = float(pagerank.get(n, float("nan")))
        out[n]["betweenness"] = float(betweenness.get(n, float("nan")))
        out[n]["clustering"] = float(clustering.get(n, float("nan")))

    frame = pd.DataFrame.from_dict(out, orient="index")
    frame.index.name = "entity"
    return frame[[m.key for m in METRICS]]


def communities(graph: nx.DiGraph, *, seed: int = 0) -> dict[str, int]:
    """Trade blocs, by greedy modularity on the undirected projection.

    Deterministic given the seed, because a module whose output changes between
    identical runs cannot be validated.
    """
    undirected = graph.to_undirected()
    if undirected.number_of_edges() == 0:
        return {}
    try:
        found = nx.community.greedy_modularity_communities(undirected, weight="weight")
    except Exception:  # noqa: BLE001 - small or degenerate graphs
        return {}
    return {
        node: index
        for index, group in enumerate(sorted(found, key=lambda g: (-len(g), sorted(g)[0])))
        for node in group
    }
