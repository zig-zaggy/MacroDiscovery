"""Harmonize FRED observations into canonical Observations.

Two things make this harmonizer different from the others.

**Real vintages.** Every other source gives one current value per period, so
`released_at` is a coarse upper bound. FRED's `realtime_start` is the exact date
a value became the published figure, so `released_at` here is the real thing --
and a series carries several observations for the same period, one per revision.

**Mixed frequency.** FRED serves daily, weekly, monthly, quarterly and annual
series side by side, which is what the `Frequency` and `Period` machinery was
built for.

The curated series set below targets the world-model prototype in
`docs/specs/world-model.md` section 6: US monetary policy, Treasury financing,
rates, activity, and markets.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, date, datetime

from ..sources.cache import CachedResponse, fingerprint
from ..sources.fred import FRED, FredRecord, FredSource, parse_fred_date
from ..types import (
    AggRule,
    CurationTier,
    EntityId,
    Frequency,
    Identity,
    Indicator,
    IndicatorId,
    Layer,
    Observation,
    Period,
    Provenance,
    Stationarity,
    Transformation,
    Unit,
)

# FRED is US-centric; series are attributed to the United States unless a
# series is explicitly international.
USA = EntityId("USA")

PERCENT = Unit("ratio", None, 0.01)
USD_BILLIONS = Unit("currency", "USD", 1e9, "current")
USD_BILLIONS_2017 = Unit("currency", "USD", 1e9, "constant_2017")
USD_MILLIONS = Unit("currency", "USD", 1e6, "current")
INDEX = Unit("index")
COUNT_THOUSANDS = Unit("count", None, 1e3)
HOURS = Unit("time")


@dataclass(frozen=True, slots=True)
class FredSeriesSpec:
    """A curated FRED series: its canonical identity and semantics."""

    series_id: str
    indicator_id: str
    label: str
    layer: Layer
    unit: Unit
    aggregation: AggRule
    stationarity: Stationarity = Stationarity.TYPICALLY_TRENDING
    frequency: Frequency = Frequency.QUARTERLY


def _s(
    series_id: str,
    indicator_id: str,
    label: str,
    layer: Layer,
    unit: Unit,
    agg: AggRule,
    freq: Frequency,
    stat: Stationarity = Stationarity.TYPICALLY_TRENDING,
) -> FredSeriesSpec:
    return FredSeriesSpec(series_id, indicator_id, label, layer, unit, agg, stat, freq)


D, W, M, Q, A = (
    Frequency.DAILY,
    Frequency.WEEKLY,
    Frequency.MONTHLY,
    Frequency.QUARTERLY,
    Frequency.ANNUAL,
)
STATIONARY = Stationarity.TYPICALLY_STATIONARY

# The world-model prototype set (world-model.md section 6). Hand-curated:
# small enough to review individually, and hand curation is what admits a
# series to automated search.
FRED_SERIES: tuple[FredSeriesSpec, ...] = (
    # --- Monetary policy and rates -------------------------------------
    _s("FEDFUNDS", "FRED.FEDFUNDS", "Federal funds effective rate",
       Layer.MONETARY, PERCENT, AggRule.RATE_WEIGHTED, M, STATIONARY),
    _s("DFF", "FRED.DFF", "Federal funds rate (daily)",
       Layer.MONETARY, PERCENT, AggRule.RATE_WEIGHTED, D, STATIONARY),
    _s("DGS1", "FRED.DGS1", "1-year Treasury constant maturity",
       Layer.MONETARY, PERCENT, AggRule.RATE_WEIGHTED, D, STATIONARY),
    _s("DGS2", "FRED.DGS2", "2-year Treasury constant maturity",
       Layer.MONETARY, PERCENT, AggRule.RATE_WEIGHTED, D, STATIONARY),
    _s("DGS5", "FRED.DGS5", "5-year Treasury constant maturity",
       Layer.MONETARY, PERCENT, AggRule.RATE_WEIGHTED, D, STATIONARY),
    _s("DGS10", "FRED.DGS10", "10-year Treasury constant maturity",
       Layer.MONETARY, PERCENT, AggRule.RATE_WEIGHTED, D, STATIONARY),
    _s("DGS30", "FRED.DGS30", "30-year Treasury constant maturity",
       Layer.MONETARY, PERCENT, AggRule.RATE_WEIGHTED, D, STATIONARY),
    _s("T10Y2Y", "FRED.T10Y2Y", "10-year minus 2-year Treasury spread",
       Layer.MONETARY, PERCENT, AggRule.RATE_WEIGHTED, D, STATIONARY),
    _s("T10Y3M", "FRED.T10Y3M", "10-year minus 3-month Treasury spread",
       Layer.MONETARY, PERCENT, AggRule.RATE_WEIGHTED, D, STATIONARY),
    _s("WALCL", "FRED.WALCL", "Federal Reserve total assets",
       Layer.MONETARY, USD_MILLIONS, AggRule.STOCK_END, W),
    _s("M2SL", "FRED.M2SL", "M2 money stock",
       Layer.MONETARY, USD_BILLIONS, AggRule.STOCK_END, M),
    _s("BOGMBASE", "FRED.MONBASE", "Monetary base",
       Layer.MONETARY, USD_MILLIONS, AggRule.STOCK_END, M),
    # --- Prices ---------------------------------------------------------
    _s("CPIAUCSL", "FRED.CPI", "Consumer price index, all urban consumers",
       Layer.MONETARY, INDEX, AggRule.RATE_WEIGHTED, M),
    _s("CPILFESL", "FRED.CPI_CORE", "Core CPI (less food and energy)",
       Layer.MONETARY, INDEX, AggRule.RATE_WEIGHTED, M),
    _s("PCEPI", "FRED.PCEPI", "PCE price index",
       Layer.MONETARY, INDEX, AggRule.RATE_WEIGHTED, M),
    _s("PPIACO", "FRED.PPI", "Producer price index, all commodities",
       Layer.MONETARY, INDEX, AggRule.RATE_WEIGHTED, M),
    _s("T5YIE", "FRED.BREAKEVEN5Y", "5-year breakeven inflation rate",
       Layer.MONETARY, PERCENT, AggRule.RATE_WEIGHTED, D, STATIONARY),
    # --- Activity -------------------------------------------------------
    _s("GDP", "FRED.GDP", "Gross domestic product",
       Layer.MONETARY, USD_BILLIONS, AggRule.FLOW, Q),
    _s("GDPC1", "FRED.GDPC1", "Real gross domestic product",
       Layer.MONETARY, USD_BILLIONS_2017, AggRule.FLOW, Q),
    _s("INDPRO", "FRED.INDPRO", "Industrial production index",
       Layer.PRODUCTION, INDEX, AggRule.RATE_WEIGHTED, M),
    _s("TCU", "FRED.CAPUTIL", "Capacity utilization, total industry",
       Layer.PRODUCTION, PERCENT, AggRule.RATE_WEIGHTED, M, STATIONARY),
    _s("PAYEMS", "FRED.PAYEMS", "All employees, total nonfarm",
       Layer.PRODUCTION, COUNT_THOUSANDS, AggRule.STOCK_AVG, M),
    _s("UNRATE", "FRED.UNRATE", "Unemployment rate",
       Layer.PRODUCTION, PERCENT, AggRule.RATE_WEIGHTED, M, STATIONARY),
    _s("CIVPART", "FRED.LFPR", "Labor force participation rate",
       Layer.PRODUCTION, PERCENT, AggRule.RATE_WEIGHTED, M, STATIONARY),
    _s("AWHMAN", "FRED.HOURS_MFG", "Average weekly hours, manufacturing",
       Layer.PRODUCTION, HOURS, AggRule.RATE_WEIGHTED, M, STATIONARY),
    _s("HOUST", "FRED.HOUSING_STARTS", "Housing starts",
       Layer.PRODUCTION, COUNT_THOUSANDS, AggRule.FLOW, M),
    _s("RSAFS", "FRED.RETAIL", "Advance retail sales",
       Layer.PRODUCTION, USD_MILLIONS, AggRule.FLOW, M),
    _s("OPHNFB", "FRED.PRODUCTIVITY",
       "Nonfarm business sector: labor productivity",
       Layer.PRODUCTION, INDEX, AggRule.RATE_WEIGHTED, Q),
    # --- Fiscal ---------------------------------------------------------
    _s("GFDEBTN", "FRED.FED_DEBT", "Federal debt, total public debt",
       Layer.MONETARY, USD_MILLIONS, AggRule.STOCK_END, Q),
    _s("FYFSD", "FRED.FED_SURPLUS", "Federal surplus or deficit",
       Layer.MONETARY, USD_MILLIONS, AggRule.FLOW, A),
    _s("GFDEGDQ188S", "FRED.DEBT_TO_GDP", "Federal debt as percent of GDP",
       Layer.MONETARY, PERCENT, AggRule.STOCK_END, Q),
    # --- Financial markets and credit ------------------------------------
    _s("VIXCLS", "FRED.VIX", "CBOE volatility index",
       Layer.FINANCIAL, INDEX, AggRule.RATE_WEIGHTED, D, STATIONARY),
    _s("SP500", "FRED.SP500", "S&P 500 index",
       Layer.FINANCIAL, INDEX, AggRule.STOCK_END, D),
    _s("BAMLH0A0HYM2", "FRED.HY_SPREAD", "ICE BofA US high yield option-adjusted spread",
       Layer.FINANCIAL, PERCENT, AggRule.RATE_WEIGHTED, D, STATIONARY),
    _s("BAMLC0A0CM", "FRED.IG_SPREAD",
       "ICE BofA US corporate option-adjusted spread",
       Layer.FINANCIAL, PERCENT, AggRule.RATE_WEIGHTED, D, STATIONARY),
    _s("NFCI", "FRED.FIN_CONDITIONS", "Chicago Fed national financial conditions index",
       Layer.FINANCIAL, INDEX, AggRule.RATE_WEIGHTED, W, STATIONARY),
    _s("TOTALSL", "FRED.CONSUMER_CREDIT", "Total consumer credit outstanding",
       Layer.FINANCIAL, USD_MILLIONS, AggRule.STOCK_END, M),
    _s("BUSLOANS", "FRED.BUSINESS_LOANS", "Commercial and industrial loans",
       Layer.FINANCIAL, USD_BILLIONS, AggRule.STOCK_END, M),
    _s("DTWEXBGS", "FRED.DOLLAR_INDEX", "Nominal broad US dollar index",
       Layer.MONETARY, INDEX, AggRule.RATE_WEIGHTED, D),
    # --- Commodities and physical ----------------------------------------
    _s("DCOILWTICO", "FRED.OIL_WTI", "Crude oil prices: WTI",
       Layer.PHYSICAL, Unit("currency", "USD", 1.0, "current"), AggRule.RATE_WEIGHTED, D),
    _s("DHHNGSP", "FRED.GAS_HENRY_HUB", "Henry Hub natural gas spot price",
       Layer.PHYSICAL, Unit("currency", "USD", 1.0, "current"), AggRule.RATE_WEIGHTED, D),
    # --- Households -------------------------------------------------------
    _s("UMCSENT", "FRED.CONSUMER_SENTIMENT", "University of Michigan consumer sentiment",
       Layer.COMPOSITION, INDEX, AggRule.RATE_WEIGHTED, M, STATIONARY),
    _s("PSAVERT", "FRED.SAVINGS_RATE", "Personal saving rate",
       Layer.COMPOSITION, PERCENT, AggRule.RATE_WEIGHTED, M, STATIONARY),
    _s("MEHOINUSA672N", "FRED.MEDIAN_INCOME", "Real median household income",
       Layer.COMPOSITION, Unit("currency", "USD", 1.0, "constant_2023"), AggRule.FLOW, A),
)

# The yield-curve spreads are differences of series we also store, so a
# "discovered" relationship between them is arithmetic, not economics.
_SPREAD_IDENTITIES = (
    Identity(
        expression="FRED.T10Y2Y = FRED.DGS10 - FRED.DGS2",
        components=tuple(IndicatorId(x) for x in ("FRED.T10Y2Y", "FRED.DGS10", "FRED.DGS2")),
        note="Term spread is a difference of two stored yields, by construction.",
    ),
)


def curated_indicators() -> list[Indicator]:
    """Registry entries for every curated FRED series."""
    out: list[Indicator] = []
    for spec in FRED_SERIES:
        identities = _SPREAD_IDENTITIES if spec.indicator_id == "FRED.T10Y2Y" else ()
        derived: tuple[IndicatorId, ...] = ()
        if spec.indicator_id == "FRED.T10Y2Y":
            derived = (IndicatorId("FRED.DGS10"), IndicatorId("FRED.DGS2"))
        out.append(
            Indicator(
                id=IndicatorId(spec.indicator_id),
                label=spec.label,
                layer=spec.layer,
                curation=CurationTier.CURATED,
                unit=spec.unit,
                aggregation_rule=spec.aggregation,
                stationarity_prior=spec.stationarity,
                identities=identities,
                derived_from=derived,
                source_mappings={FRED: spec.series_id},
            )
        )
    return out


@dataclass
class FredStats:
    seen: int = 0
    emitted: int = 0
    missing_value: int = 0
    bad_date: int = 0
    vintages: int = 0

    def summary(self) -> str:
        return (
            f"{self.emitted}/{self.seen} observations emitted "
            f"({self.vintages} carry a real vintage; dropped {self.missing_value} missing, "
            f"{self.bad_date} bad date)"
        )


class FredHarmonizer:
    """Turns FRED records into Observations with true point-in-time release dates."""

    def __init__(self, spec: FredSeriesSpec) -> None:
        self.spec = spec
        self.stats = FredStats()

    def harmonize(
        self, records: Iterator[tuple[FredRecord, CachedResponse]]
    ) -> Iterator[Observation]:
        for rec, resp in records:
            self.stats.seen += 1
            obs = self._one(rec, resp)
            if obs is not None:
                self.stats.emitted += 1
                yield obs

    def _one(self, rec: FredRecord, resp: CachedResponse) -> Observation | None:
        # FRED writes "." for an absent observation -- a market holiday, or a
        # month before the series began. That is a gap, not a zero.
        if rec.value is None:
            self.stats.missing_value += 1
            return None

        observed = parse_fred_date(rec.date)
        if observed is None:
            self.stats.bad_date += 1
            return None

        # realtime_start is the date this value became the published figure:
        # the genuine article, not the coarse upper bound other sources give.
        released = parse_fred_date(rec.realtime_start)
        if released is not None:
            self.stats.vintages += 1

        period = Period.from_date(observed, self.spec.frequency)

        return Observation(
            entity=USA,
            indicator=IndicatorId(self.spec.indicator_id),
            period=period,
            value=rec.value,
            unit=self.spec.unit,
            provenance=Provenance(
                source=FRED,
                source_series=rec.series_id,
                retrieved_at=resp.retrieved_at,
                request_fingerprint=fingerprint(str(FRED), resp.endpoint, resp.params),
                raw_cache_ref=f"{FRED}/{resp.fingerprint}",
                source_release=rec.realtime_start or None,
                transformations=(
                    Transformation(
                        kind="period_from_date",
                        detail=f"{rec.date} -> {period} ({self.spec.frequency.name})",
                        applied_at=datetime.now(UTC),
                    ),
                ),
            ),
            released_at=released,
        )


def harmonize_series(
    source: FredSource, spec: FredSeriesSpec, *, all_vintages: bool = True
) -> tuple[list[Observation], FredStats]:
    """Fetch and harmonize one curated series."""
    h = FredHarmonizer(spec)
    obs = list(
        h.harmonize(source.observations(spec.series_id, all_vintages=all_vintages))
    )
    return obs, h.stats


__all__ = [
    "FRED_SERIES",
    "FredHarmonizer",
    "FredSeriesSpec",
    "FredStats",
    "curated_indicators",
    "harmonize_series",
]
