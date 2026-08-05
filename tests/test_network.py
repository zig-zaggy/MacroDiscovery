"""Tests for network analysis, the second analytical module.

Two things matter more than the metrics themselves. The write-back path is the
only case where a module produces graph content rather than only evidence, and
the circularity guard is what stops that content being offered as evidence of
the structure it was computed from -- "trade centrality explains export value"
restates its own construction.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from macrodiscovery.modules.network import (
    NetworkAnalysis,
    NetworkConfig,
    build_graph,
    communities,
    compute_metrics,
    derived_indicators,
    indicator_id,
)
from macrodiscovery.modules.network.module import TRADE_FLOW_INDICATORS
from macrodiscovery.modules.symbolic.expression import identity_conflict
from macrodiscovery.registry.indicators import IndicatorRegistry
from macrodiscovery.types import CurationTier, IndicatorId


def _star() -> pd.DataFrame:
    """A hub-and-spoke network: HUB trades with everyone, spokes only with HUB."""
    nodes = ["HUB", "A", "B", "C", "D"]
    adj = pd.DataFrame(0.0, index=nodes, columns=nodes)
    for n in nodes[1:]:
        adj.loc["HUB", n] = 100.0
        adj.loc[n, "HUB"] = 50.0
    return adj


def _concentrated() -> pd.DataFrame:
    """X sells almost everything to one partner; Y spreads evenly."""
    nodes = ["X", "Y", "P", "Q", "R"]
    adj = pd.DataFrame(0.0, index=nodes, columns=nodes)
    adj.loc["X", "P"] = 970.0
    adj.loc["X", "Q"] = 20.0
    adj.loc["X", "R"] = 10.0
    for p in ("P", "Q", "R"):
        adj.loc["Y", p] = 100.0
    return adj


class TestGraphConstruction:
    def test_zero_entries_are_absent_edges(self) -> None:
        """Not edges of weight zero. Degree, clustering and shortest paths
        would all be wrong if every non-trading pair counted as connected."""
        adj = pd.DataFrame(
            [[0.0, 5.0], [0.0, 0.0]], index=["A", "B"], columns=["A", "B"]
        )
        g = build_graph(adj)
        assert g.number_of_edges() == 1
        assert g.number_of_nodes() == 2

    def test_self_loops_are_dropped(self) -> None:
        adj = pd.DataFrame([[9.0, 1.0], [1.0, 9.0]], index=["A", "B"], columns=["A", "B"])
        assert not any(u == v for u, v in build_graph(adj).edges())


class TestMetrics:
    def test_hub_has_highest_centrality(self) -> None:
        f = compute_metrics(build_graph(_star()))
        assert f["pagerank"].idxmax() == "HUB"
        assert f["out_degree"]["HUB"] == 4

    def test_concentration_distinguishes_dependence_from_diversity(self) -> None:
        """The Herfindahl index is the exposure measure a shock propagates
        through, so it must separate one-customer from many-customer."""
        f = compute_metrics(build_graph(_concentrated()))
        assert f["export_concentration"]["X"] > 0.9
        assert f["export_concentration"]["Y"] == pytest.approx(1 / 3, abs=0.01)

    def test_a_country_with_no_flows_is_nan_not_zero(self) -> None:
        """'No trade' and 'perfectly diversified trade' are opposite states.
        Returning 0 would make an isolated country look maximally diverse."""
        adj = _star()
        adj.loc["E"] = 0.0
        adj["E"] = 0.0
        f = compute_metrics(build_graph(adj))
        assert np.isnan(f["export_concentration"]["E"])
        assert np.isnan(f["out_strength"]["E"])

    def test_eigenvector_uses_the_strongly_connected_component(self) -> None:
        """The trade graph is weakly but not strongly connected: countries with
        no outgoing edges make the eigenvector non-unique, and networkx refuses
        rather than inventing an answer."""
        adj = _star()
        adj.loc["SINK"] = 0.0
        adj["SINK"] = 0.0
        adj.loc["HUB", "SINK"] = 10.0  # incoming only
        f = compute_metrics(build_graph(adj))
        assert f["eigenvector"].notna().sum() >= 4
        assert np.isnan(f["eigenvector"]["SINK"])

    def test_betweenness_treats_large_flows_as_proximity(self) -> None:
        """Weighted betweenness reads weight as DISTANCE, but trade value is
        closeness. Without inverting, the biggest traders would look furthest
        apart and the metric would mean the opposite of its name."""
        f = compute_metrics(build_graph(_star()))
        assert f["betweenness"]["HUB"] > f["betweenness"]["A"]

    def test_communities_are_deterministic(self) -> None:
        g = build_graph(_star())
        assert communities(g, seed=0) == communities(g, seed=0)


class TestWriteBack:
    def test_derived_indicators_are_validated_by_construction(self) -> None:
        """This module defines their semantics, so there is no inferred label
        to check against data."""
        for ind in derived_indicators():
            assert ind.curation is CurationTier.VALIDATED
            assert ind.unit is not None
            assert ind.searchable

    def test_every_metric_records_its_inputs(self) -> None:
        """derived_from is not documentation -- it is what the circularity
        filter reads. Empty here means the guard is decorative."""
        for ind in derived_indicators():
            assert ind.derived_from, f"{ind.id} records no inputs"
            assert "NE.EXP.GNFS.CD" in ind.derived_from

    def test_indicators_are_namespaced(self) -> None:
        """So a computed metric is never mistaken for a source measurement."""
        assert all(str(i.id).startswith("NET.TRADE.") for i in derived_indicators())


class TestCircularityGuard:
    """The rule the spec insisted on: a derived indicator must never be
    treated as independent evidence of the structure it came from."""

    def _registry(self) -> IndicatorRegistry:
        from macrodiscovery.types import AggRule, Indicator, Layer, Stationarity, Unit

        reg = IndicatorRegistry(derived_indicators())
        for ident in (*TRADE_FLOW_INDICATORS, IndicatorId("NY.GDP.MKTP.CD")):
            reg.add(
                Indicator(
                    id=ident, label=str(ident), layer=Layer.TRADE,
                    curation=CurationTier.CURATED,
                    unit=Unit("currency", "USD"), aggregation_rule=AggRule.FLOW,
                    stationarity_prior=Stationarity.TYPICALLY_TRENDING,
                )
            )
        return reg

    def test_blocks_centrality_against_trade_flows(self) -> None:
        """out-strength IS total exports. 'Trade centrality explains export
        value' restates its own construction."""
        reg = self._registry()
        why = identity_conflict(
            indicator_id("out_strength"), {"NE.EXP.GNFS.CD"}, reg.get
        )
        assert "computed from" in why

    def test_permits_centrality_against_unrelated_variables(self) -> None:
        reg = self._registry()
        assert identity_conflict(
            indicator_id("eigenvector"), {"NY.GDP.MKTP.CD"}, reg.get
        ) == ""


class TestModuleContract:
    def test_declares_that_it_produces_indicators(self) -> None:
        """Orchestration needs this to run network analysis before modules
        that would consume its output."""
        assert NetworkAnalysis.produces_indicators is True

    def test_is_registered_by_name(self) -> None:
        from macrodiscovery.modules.base import get_module, registered

        assert "network_analysis" in registered()
        assert get_module("network_analysis") is NetworkAnalysis

    def test_requirements_declare_relations_not_a_panel(self) -> None:
        """The second module reads the relation store, which the contract had
        to accommodate without reshaping for symbolic regression's needs."""
        from macrodiscovery.graph.relations import RelationStore

        mod = NetworkAnalysis(RelationStore("."), NetworkConfig())
        req = mod.requirements()
        assert req.indicators == ()
        assert "relation store" in req.note

    def test_explain_states_it_is_not_causal(self) -> None:
        from datetime import UTC, datetime

        from macrodiscovery.graph.relations import RelationStore
        from macrodiscovery.modules.base import Evidence, RunProvenance, Scope

        mod = NetworkAnalysis(RelationStore("."), NetworkConfig())
        ev = Evidence(
            kind="network_position", claim="X ranks highest",
            subject=(indicator_id("eigenvector"),), support=0.5,
            scope=Scope((), 2022, 2022),
            provenance=RunProvenance("network_analysis", "0.1.0", "v", 0,
                                     created_at=datetime(2026, 1, 1, tzinfo=UTC)),
            detail={"metric": "eigenvector", "year": 2022, "relation_kind": "trades_with",
                    "n_nodes": 10, "n_edges": 20, "top": [("USA", 0.5)]},
        )
        text = mod.explain(ev)
        assert "not a causal claim" in text
