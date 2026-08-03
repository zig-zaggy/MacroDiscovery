"""Tests for assisted curation.

The critical test here is `test_proposer_never_contradicts_seed`. Auto-promotion
skips human review, so its licence to do so rests entirely on the proposer never
being confidently wrong. The hand-curated seed is the only ground truth
available, and any auto-promotable disagreement with it is a bug that would put
wrong metadata into the tier that feeds automated search.
"""

from __future__ import annotations

import pytest

from macrodiscovery.registry.curation import (
    Confidence,
    parse_unit,
    propose,
    propose_aggregation,
    propose_layer,
)
from macrodiscovery.registry.indicators import CURATED_SEED
from macrodiscovery.types import AggRule, CurationTier, Layer


class TestUnitParsing:
    @pytest.mark.parametrize(
        "name,dimension,currency,basis",
        [
            ("GDP (current US$)", "currency", "USD", "current"),
            ("GDP (constant 2015 US$)", "currency", "USD", "constant_2015"),
            ("GDP, PPP (constant 2017 international $)", "currency", "USD", "ppp_2017"),
            ("Inflation (annual %)", "ratio", None, None),
            ("Trade (% of GDP)", "ratio", None, None),
            ("Life expectancy at birth (years)", "time", None, None),
            ("Electricity production (GWh)", "energy", None, None),
        ],
    )
    def test_parses_common_units(
        self, name: str, dimension: str, currency: str | None, basis: str | None
    ) -> None:
        p = parse_unit(name)
        assert p.unit.dimension == dimension
        assert p.unit.currency == currency
        assert p.unit.basis == basis

    def test_per_capita_is_intensive(self) -> None:
        """Conflating per-capita with totals would let dimensional analysis
        pass equations that mix intensive and extensive quantities."""
        assert parse_unit("GDP per capita (current US$)").unit.dimension == "currency/person"
        assert parse_unit("GDP (current US$)").unit.dimension == "currency"

    def test_oil_equivalent_is_energy_not_mass(self) -> None:
        """'kg of oil equivalent' is an energy proxy. Calling it mass would
        make dimensional analysis reject valid energy-intensity candidates."""
        p = parse_unit("Energy use (kg of oil equivalent per capita)")
        assert p.unit.dimension == "energy/person"

    def test_unparseable_yields_unknown_not_a_guess(self) -> None:
        p = parse_unit("Some indicator with no unit")
        assert p.unit.dimension == "unknown"
        assert p.confidence is Confidence.NONE


class TestLayerInference:
    def test_id_prefix_beats_missing_topics(self) -> None:
        """81% of WDI indicators have no topic tags, so the ID convention is
        the load-bearing signal."""
        layer, conf = propose_layer([], "NY.GDP.MKTP.CD")
        assert layer is Layer.MONETARY
        assert conf is Confidence.HIGH

    @pytest.mark.parametrize(
        "indicator_id,layer",
        [
            ("SH.XPD.CHEX.GD.ZS", Layer.HEALTH),
            ("EN.GHG.CO2.MT.CE.AR5", Layer.ENVIRONMENT),
            ("EG.USE.PCAP.KG.OE", Layer.PHYSICAL),
            ("NE.EXP.GNFS.CD", Layer.TRADE),
            ("SE.SEC.ENRR", Layer.INSTITUTIONS),
            ("IP.PAT.RESD", Layer.INNOVATION),
            ("DT.DOD.DECT.CD", Layer.FINANCIAL),
        ],
    )
    def test_prefixes_map_to_layers(self, indicator_id: str, layer: Layer) -> None:
        assert propose_layer([], indicator_id)[0] is layer

    def test_unresolvable_returns_none(self) -> None:
        layer, conf = propose_layer([], "ZZZ.NONSENSE")
        assert layer is None
        assert conf is Confidence.NONE


class TestAggregationInference:
    def test_ratio_follows_its_numerator(self) -> None:
        """A '% of GDP' flow is a flow. Averaging quarters would understate
        the annual figure, because numerator and denominator both accumulate."""
        rule, conf = propose_aggregation(
            "Current health expenditure (% of GDP)", parse_unit("x (% of GDP)").unit,
            "SH.XPD.CHEX.GD.ZS",
        )
        assert rule is AggRule.FLOW
        assert conf is Confidence.HIGH

    def test_debt_ratio_is_a_stock(self) -> None:
        rule, _ = propose_aggregation(
            "Central government debt, total (% of GDP)",
            parse_unit("x (% of GDP)").unit, "GC.DOD.TOTL.GD.ZS",
        )
        assert rule is AggRule.STOCK_END

    def test_growth_rate_is_rate_weighted(self) -> None:
        rule, _ = propose_aggregation(
            "Population growth (annual %)", parse_unit("x (annual %)").unit, "SP.POP.GROW"
        )
        assert rule is AggRule.RATE_WEIGHTED

    def test_per_capita_currency_is_a_flow(self) -> None:
        rule, _ = propose_aggregation(
            "GDP per capita (current US$)",
            parse_unit("GDP per capita (current US$)").unit, "NY.GDP.PCAP.CD",
        )
        assert rule is AggRule.FLOW


class TestSeedAgreement:
    """The proposer is only allowed to auto-promote because it is checked here."""

    def test_proposer_never_contradicts_seed(self) -> None:
        """No auto-promotable proposal may disagree with hand curation.

        A disagreement here means the proposer would write wrong metadata into
        the curated tier without review -- which would disable the dimensional
        and identity filters precisely where they are trusted most.
        """
        failures = []
        for hand in CURATED_SEED:
            p = propose(str(hand.id), hand.label, [], "")
            if not p.auto_promotable:
                continue  # Flagged for review is always an acceptable answer.
            if p.layer is not hand.layer:
                failures.append(f"{hand.id}: layer {p.layer} != {hand.layer}")
            if hand.unit and p.unit.unit.dimension != hand.unit.dimension:
                failures.append(
                    f"{hand.id}: dimension {p.unit.unit.dimension} != {hand.unit.dimension}"
                )
            if hand.aggregation_rule and p.aggregation is not hand.aggregation_rule:
                failures.append(
                    f"{hand.id}: aggregation {p.aggregation} != {hand.aggregation_rule}"
                )
        assert not failures, "auto-promotable proposals contradict hand curation:\n" + "\n".join(
            failures
        )

    def test_uncertainty_is_expressed_as_low_confidence(self) -> None:
        """When the proposer cannot tell, it must say so rather than guess."""
        p = propose("XX.UNKNOWN.THING", "Some measure with no unit", [], "")
        assert not p.auto_promotable
        assert p.confidence in {Confidence.NONE, Confidence.LOW}


class TestPromotion:
    def test_seed_wins_over_proposal(self) -> None:
        from macrodiscovery.registry.promote import build_registry
        from macrodiscovery.sources.base import SeriesDescriptor
        from macrodiscovery.types import SourceId

        descs = [
            SeriesDescriptor(
                native_id="NY.GDP.MKTP.CD",
                name="GDP (current US$)",
                source=SourceId("worldbank"),
            )
        ]
        registry, report = build_registry(descs)
        gdp = registry.get("NY.GDP.MKTP.CD")
        assert gdp is not None
        # The hand-curated entry carries identities the proposer cannot infer.
        assert gdp.identities
        assert report.auto_promoted == 0

    def test_uncurated_are_not_searchable(self) -> None:
        from macrodiscovery.registry.promote import build_registry
        from macrodiscovery.sources.base import SeriesDescriptor
        from macrodiscovery.types import SourceId

        descs = [
            SeriesDescriptor(
                native_id="ZZ.MYSTERY",
                name="Mystery indicator",
                source=SourceId("worldbank"),
            )
        ]
        registry, report = build_registry(descs)
        mystery = registry.get("ZZ.MYSTERY")
        assert mystery is not None
        assert mystery.curation is CurationTier.UNCURATED
        assert not mystery.searchable
        assert report.uncurated == 1
