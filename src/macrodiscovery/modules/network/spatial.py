"""Spatial lags: trade-weighted averages of partner countries' indicators.

The standard spillover channel, made a first-class variable. A country's
export markets slowing down is a demand shock it did not choose; encoding
"conditions among MY partners, weighted by how much I trade with them" lets
every module treat spillover exposure as an ordinary candidate variable
instead of re-deriving it privately.

For country i in year t with export flows w_ij:

    partner_x(i, t) = sum_j w_ij * x_j(t) / sum_j w_ij

Export weights, deliberately: the question these variables answer is "what is
happening in the markets I sell into", the demand-side channel that transmits
recessions. An import-weighted variant would measure supply-side exposure and
can be added as its own spec.

On `derived_from`, a deliberate decision: these indicators record the trade
flows (their weights) but NOT the partner-side indicator they average. The
identity guard exists to block arithmetic restatements of the SAME entity's
data. Partner GDP growth is other countries' data; blocking it as a predictor
of own growth would exclude exactly the spillover hypothesis the variable
exists to test. The cross-entity construction is stated in each indicator's
description, and the trade-flow weights ARE recorded, so predicting trade
values from these stays blocked.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime

import numpy as np
import pandas as pd

from ...graph.relations import RelationStore
from ...graph.store import ObservationStore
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
from .module import NETWORK, PREFIX, TRADE_FLOW_INDICATORS

VERSION = "0.1.0"


@dataclass(frozen=True, slots=True)
class SpatialSpec:
    """One partner-weighted indicator to derive."""

    key: str                 # Suffix: NET.TRADE.<key>
    source: str              # The indicator averaged over partners
    label: str
    unit: Unit
    description: str


SPATIAL_SPECS: tuple[SpatialSpec, ...] = (
    SpatialSpec(
        key="PARTNER_GROWTH",
        source="NY.GDP.MKTP.KD.ZG",
        label="Trade-weighted partner GDP growth",
        unit=Unit("ratio", None, 0.01),
        description=(
            "Export-weighted average of partner countries' real GDP growth: "
            "demand conditions in the markets a country sells into. "
            "Cross-entity by construction -- averages OTHER countries' "
            "growth, so it is not an identity with own growth."
        ),
    ),
    SpatialSpec(
        key="PARTNER_GDPPC",
        source="NY.GDP.PCAP.CD",
        label="Trade-weighted partner GDP per capita",
        unit=Unit("currency/person", "USD", 1.0, "current"),
        description=(
            "Export-weighted average of partner countries' GDP per capita: "
            "the income level of a country's export markets. Cross-entity by "
            "construction."
        ),
    ),
)


def spatial_indicator(spec: SpatialSpec) -> Indicator:
    return Indicator(
        id=IndicatorId(f"{PREFIX}.{spec.key}"),
        label=spec.label,
        layer=Layer.TRADE,
        curation=CurationTier.VALIDATED,  # Computed; semantics defined here.
        unit=spec.unit,
        aggregation_rule=AggRule.RATE_WEIGHTED,
        stationarity_prior=Stationarity.UNKNOWN,
        # Weights only -- see the module docstring for why the averaged
        # indicator is deliberately absent.
        derived_from=TRADE_FLOW_INDICATORS,
        source_mappings={NETWORK: spec.key.lower()},
        description=spec.description,
    )


def compute_spatial_lags(
    relations: RelationStore,
    store: ObservationStore,
    *,
    specs: tuple[SpatialSpec, ...] = SPATIAL_SPECS,
    reconcile: str = "reporter",
    start: int | None = None,
    end: int | None = None,
    min_partners: int = 3,
) -> tuple[list[Observation], list[Indicator]]:
    """Derive partner-weighted observations for every year with trade edges.

    A country needs at least `min_partners` partners with data before the
    average is stored: a "trade-weighted partner average" over one partner is
    that partner's number wearing a fancier name.
    """
    rel_df = relations.read(["trades_with"])
    if rel_df.empty:
        return [], []
    years = sorted({int(y) for y in rel_df["year"].unique()})
    if start is not None:
        years = [y for y in years if y >= start]
    if end is not None:
        years = [y for y in years if y <= end]

    retrieved = datetime.now(UTC)
    observations: list[Observation] = []

    for spec in specs:
        values = store.read([spec.source])
        if values.empty:
            continue
        by_year: dict[int, pd.Series] = {
            int(y): grp.drop_duplicates("entity", keep="last").set_index("entity")["value"]
            for y, grp in values.groupby("year")
        }

        for year in years:
            x = by_year.get(year)
            if x is None or x.empty:
                continue
            adjacency = relations.adjacency("trades_with", year, reconcile=reconcile)
            if adjacency.empty:
                continue
            # Rows are exporters, columns their destinations. Restrict to
            # destinations with data this year; renormalise over those.
            partners = [c for c in adjacency.columns if c in x.index]
            if not partners:
                continue
            w = adjacency[partners]
            xv = x.loc[partners].to_numpy(dtype=float)
            weight_sum = w.sum(axis=1)
            n_covered = (w > 0).sum(axis=1)
            weighted = w.to_numpy(dtype=float) @ xv

            for i, entity in enumerate(w.index):
                if n_covered.iloc[i] < min_partners or weight_sum.iloc[i] <= 0:
                    continue
                value = weighted[i] / float(weight_sum.iloc[i])
                if not np.isfinite(value):
                    continue
                observations.append(
                    Observation(
                        entity=EntityId(str(entity)),
                        indicator=IndicatorId(f"{PREFIX}.{spec.key}"),
                        period=Period.annual(year),
                        value=float(value),
                        unit=spec.unit,
                        provenance=Provenance(
                            source=NETWORK,
                            source_series=f"spatial:{spec.key}:{spec.source}",
                            retrieved_at=retrieved,
                            request_fingerprint=relations.dataset_version(),
                            raw_cache_ref=f"{NETWORK}/spatial/{spec.key}/{year}",
                            source_release=f"spatial_lag=={VERSION}",
                            transformations=(
                                Transformation(
                                    kind="spatial_lag",
                                    detail=(
                                        f"export-weighted mean of {spec.source} over "
                                        f"{int(n_covered.iloc[i])} partners, "
                                        f"reconcile={reconcile}"
                                    ),
                                    applied_at=retrieved,
                                ),
                            ),
                        ),
                        released_at=retrieved.date(),
                    )
                )

    return observations, [spatial_indicator(s) for s in specs]
