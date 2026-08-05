"""Network analysis: the second analytical module.

Dual role, and the only module that writes graph content rather than only
evidence. It emits `network_position` evidence about where countries sit in the
trade network, and it writes derived indicators -- centrality, concentration,
community -- back into the observation store, where every other module can use
them as ordinary candidate variables.

That write-back is what makes structural position a shared feature rather than
something each analysis recomputes privately. It also carries the one rule that
matters: **a derived indicator must never be treated as independent evidence of
the structure it was computed from.** Trade centrality predicting an outcome is
interesting; trade centrality predicting trade volume is arithmetic. Every
derived indicator records its inputs in `derived_from`, and the hypothesis
engine's identity filter already excludes candidates on that basis.

See `docs/specs/knowledge-graph.md` section 6 and `module-contract.md` section 5.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import pandas as pd

from ...graph.relations import RelationStore
from ...types import (
    AggRule,
    CurationTier,
    EntityId,
    Indicator,
    IndicatorId,
    Layer,
    Observation,
    Period,
    Provenance,
    SourceId,
    Stationarity,
    Transformation,
    Unit,
)
from ..base import (
    AnalyticalModule,
    DataRequirement,
    Evidence,
    GraphSlice,
    ModuleResult,
    RunContext,
    RunProvenance,
    Scope,
    register,
)
from .metrics import METRIC_BY_KEY, METRICS, build_graph, communities, compute_metrics

VERSION = "0.1.0"
NETWORK = SourceId("network_analysis")

# Derived indicators are namespaced so they are never mistaken for a source
# measurement, and so `derived_from` is visibly populated.
PREFIX = "NET.TRADE"


def indicator_id(metric: str) -> IndicatorId:
    return IndicatorId(f"{PREFIX}.{metric.upper()}")


_UNITS = {
    "currency": Unit("currency", "USD", 1.0, "current"),
    "count": Unit("count"),
    "index": Unit("index"),
}


# Observation-side indicators that measure the same trade flows these metrics
# are computed from. A network metric predicting any of these is arithmetic
# dressed as a finding: out-strength IS total exports, so "trade centrality
# explains export value" restates its own construction.
#
# The circularity filter reads `derived_from`, so naming them here is what
# makes the guard operative rather than decorative.
TRADE_FLOW_INDICATORS: tuple[IndicatorId, ...] = tuple(
    IndicatorId(x)
    for x in (
        "NE.EXP.GNFS.CD",     # Exports of goods and services (current US$)
        "NE.IMP.GNFS.CD",     # Imports of goods and services (current US$)
        "NE.EXP.GNFS.ZS",     # Exports (% of GDP)
        "NE.IMP.GNFS.ZS",     # Imports (% of GDP)
        "NE.TRD.GNFS.ZS",     # Trade (% of GDP)
        "TX.VAL.MRCH.CD.WT",  # Merchandise exports
        "TM.VAL.MRCH.CD.WT",  # Merchandise imports
        "PWT.CSH_X",          # Share of merchandise exports in GDP
        "PWT.CSH_M",          # Share of merchandise imports in GDP
    )
)


def derived_indicators(
    source_indicators: tuple[IndicatorId, ...] = TRADE_FLOW_INDICATORS,
) -> list[Indicator]:
    """Registry entries for every metric this module writes.

    `derived_from` is not documentation. It is what the hypothesis engine's
    circularity filter reads, so a metric computed from trade flows can never
    be offered as a predictor of trade flows.
    """
    out: list[Indicator] = []
    for spec in METRICS:
        out.append(
            Indicator(
                id=indicator_id(spec.key),
                label=spec.label,
                layer=Layer.TRADE,
                # Computed, not inferred from a label -- these are VALIDATED by
                # construction, since this module defines their semantics.
                curation=CurationTier.VALIDATED,
                unit=_UNITS[spec.dimension],
                aggregation_rule=(
                    AggRule.FLOW if spec.dimension == "currency" else AggRule.RATE_WEIGHTED
                ),
                stationarity_prior=Stationarity.UNKNOWN,
                derived_from=source_indicators,
                source_mappings={NETWORK: spec.key},
                description=spec.interpretation,
            )
        )
    out.append(
        Indicator(
            id=indicator_id("community"),
            label="Trade bloc (community index)",
            layer=Layer.TRADE,
            curation=CurationTier.VALIDATED,
            unit=Unit("index"),
            aggregation_rule=AggRule.STOCK_END,
            stationarity_prior=Stationarity.UNKNOWN,
            derived_from=source_indicators,
            source_mappings={NETWORK: "community"},
            description=(
                "Greedy-modularity community over the undirected trade graph. "
                "A label, not a magnitude: community 3 is not greater than 1."
            ),
        )
    )
    return out


@dataclass(frozen=True, slots=True)
class NetworkConfig:
    relation_kind: str = "trades_with"
    start: int | None = None
    end: int | None = None
    reconcile: str = "reporter"
    min_value: float = 0.0
    include_communities: bool = True


@dataclass
class NetworkOutput:
    """What a run produced: evidence, plus observations to write back."""

    observations: list[Observation]
    indicators: list[Indicator]
    per_year: dict[int, pd.DataFrame]


class NetworkAnalysis(AnalyticalModule):
    """Computes structural position from the relation store."""

    name = "network_analysis"
    version = VERSION
    evidence_kinds = frozenset({"network_position", "network_mechanism"})
    produces_indicators = True  # Must run before modules that consume its output.

    def __init__(self, relations: RelationStore, config: NetworkConfig | None = None) -> None:
        self.relations = relations
        self.config = config or NetworkConfig()
        self.output: NetworkOutput | None = None

    # -- contract --------------------------------------------------------

    def requirements(self, question: Any = None) -> DataRequirement:
        return DataRequirement(
            indicators=(),
            min_entities=10,
            min_periods=1,
            layers=frozenset({Layer.TRADE}),
            note=(
                "reads the relation store rather than a panel; needs bilateral "
                "flows, not country-year observations"
            ),
        )

    def explain(self, evidence: Evidence) -> str:
        d = evidence.detail
        spec = METRIC_BY_KEY.get(str(d.get("metric", "")))
        lines = [
            evidence.claim,
            "",
            f"Metric:    {spec.label if spec else d.get('metric')}",
            f"Means:     {spec.interpretation if spec else '—'}",
            f"Computed:  from {d.get('n_edges'):,} {d.get('relation_kind')} edges "
            f"among {d.get('n_nodes')} countries in {d.get('year')}",
            f"Scope:     {evidence.scope.describe()}",
        ]
        if d.get("top"):
            lines += ["", "Highest:"]
            lines += [f"  {e:<5} {v:,.4g}" for e, v in list(d["top"])[:5]]
        if evidence.caveats:
            lines += ["", "Caveats:"] + [f"  - {c}" for c in evidence.caveats]
        lines += [
            "",
            "This describes structural position, not a causal claim. A country "
            "central in trade is not thereby caused to grow.",
        ]
        return "\n".join(lines)

    # -- execution -------------------------------------------------------

    def run(self, data: GraphSlice, context: RunContext) -> ModuleResult:
        started = time.monotonic()
        result = ModuleResult(module=self.name)
        cfg = self.config

        years = self._years()
        if not years:
            result.failed = f"no {cfg.relation_kind} relations in the store"
            return result

        observations: list[Observation] = []
        per_year: dict[int, pd.DataFrame] = {}
        retrieved = datetime.now(UTC)

        for year in years:
            adjacency = self.relations.adjacency(
                cfg.relation_kind, year, reconcile=cfg.reconcile
            )
            if adjacency.empty:
                continue
            graph = build_graph(adjacency, min_value=cfg.min_value)
            if graph.number_of_edges() == 0:
                continue

            frame = compute_metrics(graph)
            if cfg.include_communities:
                found = communities(graph, seed=context.seed)
                frame["community"] = pd.Series(found, dtype="float64")
            per_year[year] = frame

            observations.extend(
                self._to_observations(frame, year, graph.number_of_edges(), retrieved)
            )
            result.evidence.extend(
                self._to_evidence(frame, year, graph, data, context)
            )

        if not per_year:
            result.failed = "no year produced a non-empty trade graph"
            return result

        self.output = NetworkOutput(
            observations=observations,
            indicators=derived_indicators(),
            per_year=per_year,
        )
        result.notes.append(
            f"computed {len(METRICS) + 1} metrics for {len(per_year)} years; "
            f"{len(observations):,} derived observations ready to write back"
        )
        result.seconds = time.monotonic() - started
        return result

    def _years(self) -> list[int]:
        df = self.relations.read([self.config.relation_kind])
        if df.empty:
            return []
        years = sorted({int(y) for y in df["year"].unique()})
        if self.config.start is not None:
            years = [y for y in years if y >= self.config.start]
        if self.config.end is not None:
            years = [y for y in years if y <= self.config.end]
        return years

    def _to_observations(
        self, frame: pd.DataFrame, year: int, n_edges: int, retrieved: datetime
    ) -> list[Observation]:
        out: list[Observation] = []
        for metric in frame.columns:
            spec = METRIC_BY_KEY.get(metric)
            unit = _UNITS[spec.dimension] if spec else Unit("index")
            ident = indicator_id(metric)
            for entity, value in frame[metric].items():
                if pd.isna(value):
                    # A metric that could not be computed is absent, not zero.
                    continue
                out.append(
                    Observation(
                        entity=EntityId(str(entity)),
                        indicator=ident,
                        period=Period.annual(year),
                        value=float(value),
                        unit=unit,
                        provenance=Provenance(
                            source=NETWORK,
                            source_series=f"{self.config.relation_kind}:{metric}",
                            retrieved_at=retrieved,
                            request_fingerprint=self.relations.dataset_version(),
                            raw_cache_ref=f"{NETWORK}/{self.config.relation_kind}/{year}",
                            source_release=f"{self.name}=={self.version}",
                            transformations=(
                                Transformation(
                                    kind="network_metric",
                                    detail=(
                                        f"{metric} over {n_edges} "
                                        f"{self.config.relation_kind} edges, "
                                        f"reconcile={self.config.reconcile}"
                                    ),
                                    applied_at=retrieved,
                                ),
                            ),
                        ),
                        # Derived from a computation, not a publication. The
                        # relation store's version pins what it was computed
                        # from; there is no separate release date to claim.
                        released_at=retrieved.date(),
                    )
                )
        return out

    def _to_evidence(
        self,
        frame: pd.DataFrame,
        year: int,
        graph: Any,
        data: GraphSlice,
        context: RunContext,
    ) -> list[Evidence]:
        out: list[Evidence] = []
        entities = tuple(EntityId(str(e)) for e in frame.index)
        scope = Scope(
            entities=entities, year_min=year, year_max=year,
            layers=frozenset({Layer.TRADE}),
        )
        caveats = [
            "structural position, not a causal claim",
            f"computed from {self.config.relation_kind} relations reconciled by "
            f"'{self.config.reconcile}'; a different reconciliation gives "
            f"different positions",
        ]
        if self.config.reconcile == "reporter" and self.relations.read(
            [self.config.relation_kind], start=year, end=year
        )["reported_by"].nunique() < 2:
            caveats.append(
                "only one flow direction was ingested, so every edge has a "
                "single reporting side and mirror discrepancies are invisible"
            )

        for metric in ("eigenvector", "betweenness", "export_concentration"):
            if metric not in frame.columns:
                continue
            series = frame[metric].dropna().sort_values(ascending=False)
            if series.empty:
                continue
            spec = METRIC_BY_KEY[metric]
            top = [(str(k), float(v)) for k, v in series.head(8).items()]
            # support is the metric's own spread: a measure where every country
            # scores alike carries little information about position.
            spread = float(series.max() - series.min())
            support = float(min(1.0, spread)) if spec.dimension == "index" else 0.5
            out.append(
                Evidence(
                    kind="network_position",
                    claim=(
                        f"In {year}, {top[0][0]} ranks highest on {spec.label.lower()} "
                        f"({top[0][1]:,.4g}) across {len(series)} countries"
                    ),
                    subject=(indicator_id(metric),),
                    support=support,
                    scope=scope,
                    detail={
                        "metric": metric,
                        "year": year,
                        "relation_kind": self.config.relation_kind,
                        "n_nodes": graph.number_of_nodes(),
                        "n_edges": graph.number_of_edges(),
                        "top": top,
                        "spread": spread,
                    },
                    caveats=tuple(caveats),
                    provenance=RunProvenance(
                        module=self.name,
                        module_version=self.version,
                        dataset_version=self.relations.dataset_version(),
                        seed=context.seed,
                    ),
                )
            )
        return out


register(NetworkAnalysis)
