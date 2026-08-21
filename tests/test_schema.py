"""Tests for the master schema: relations, concepts, and curation validation.

The curation-validation tests are the important ones. They encode the lesson of
22 auto-promoted indicators whose stored units contradicted their own values:
"someone filled in the metadata" and "the metadata was checked against the
data" are different claims, and conflating them puts wrong units into the one
place dimensional analysis is trusted.
"""

from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd
import pytest

from macrodiscovery.graph.relations import RelationStore
from macrodiscovery.registry.indicators import IndicatorRegistry
from macrodiscovery.registry.validate import (
    check_range_plausible,
    check_sign,
    check_variation,
    validate_indicator,
    validate_registry,
)
from macrodiscovery.types import (
    AggRule,
    CommodityId,
    Concept,
    ConceptId,
    CurationRecord,
    CurationTier,
    EntityId,
    Flag,
    Indicator,
    IndicatorId,
    Layer,
    Period,
    Provenance,
    Relation,
    RelationKind,
    SourceId,
    Stationarity,
    Unit,
)

PROV = Provenance(
    source=SourceId("comtrade"), source_series="X",
    retrieved_at=datetime(2026, 1, 1, tzinfo=UTC),
    request_fingerprint="f", raw_cache_ref="comtrade/f",
)
USD = Unit("currency", "USD", 1.0, "current")
RATIO = Unit("ratio", None, 0.01)


def _rel(src: str, tgt: str, year: int, value: float, **kw: object) -> Relation:
    return Relation(
        source=EntityId(src), target=EntityId(tgt), kind=RelationKind.TRADES_WITH,
        period=Period.annual(year), value=value, unit=USD, provenance=PROV, **kw,  # type: ignore[arg-type]
    )


def _ind(ident: str, label: str, unit: Unit | None, tier: CurationTier) -> Indicator:
    return Indicator(
        id=IndicatorId(ident), label=label, layer=Layer.HEALTH, curation=tier,
        unit=unit, aggregation_rule=AggRule.RATE_WEIGHTED if unit else None,
        stationarity_prior=Stationarity.TYPICALLY_STATIONARY,
    )


class TestRelation:
    def test_stores_a_directed_bilateral_fact(self) -> None:
        """The thing Observation could not express."""
        r = _rel("DEU", "FRA", 2015, 4.7e10)
        assert r.pair == ("DEU", "FRA")
        assert r.source != r.target

    def test_rejects_self_relations(self) -> None:
        with pytest.raises(ValueError, match="self-relation"):
            _rel("DEU", "DEU", 2015, 1.0)

    def test_rejects_nan(self) -> None:
        """An absent flow is the absence of a Relation, not a zero."""
        with pytest.raises(ValueError, match="must not be NaN"):
            _rel("DEU", "FRA", 2015, float("nan"))

    def test_release_date_fails_closed(self) -> None:
        r = _rel("DEU", "FRA", 2015, 1.0)
        assert not r.knowable_at(date(2030, 1, 1))
        dated = _rel("DEU", "FRA", 2015, 1.0, released_at=date(2016, 6, 1))
        assert dated.knowable_at(date(2016, 6, 1))
        assert not dated.knowable_at(date(2016, 5, 31))


class TestRelationStore:
    def test_roundtrip_preserves_everything(self, tmp_path: Path) -> None:
        store = RelationStore(tmp_path / "rel")
        original = _rel(
            "DEU", "FRA", 2015, 4.7e10,
            reported_by=EntityId("DEU"), commodity=CommodityId("27"),
            released_at=date(2016, 6, 1), flags=frozenset({Flag.ESTIMATED}),
        )
        store.write([original])
        restored = store.relations()
        assert len(restored) == 1
        assert restored[0] == original

    def test_keeps_both_reporting_sides(self, tmp_path: Path) -> None:
        """Averaging them would destroy a signal that tracks smuggling,
        transfer pricing and statistical capacity."""
        store = RelationStore(tmp_path / "rel")
        store.write([
            _rel("DEU", "FRA", 2015, 100.0, reported_by=EntityId("DEU")),
            _rel("DEU", "FRA", 2015, 92.0, reported_by=EntityId("FRA")),
        ])
        assert len(store.relations()) == 2

    def test_reporting_discrepancy_is_surfaced(self, tmp_path: Path) -> None:
        store = RelationStore(tmp_path / "rel")
        store.write([
            _rel("DEU", "FRA", 2015, 100.0, reported_by=EntityId("DEU")),
            _rel("DEU", "FRA", 2015, 80.0, reported_by=EntityId("FRA")),
        ])
        disc = store.reporting_discrepancy("trades_with", 2015)
        assert len(disc) == 1
        assert disc.iloc[0]["ratio"] == pytest.approx(1.25)

    def test_adjacency_matrix(self, tmp_path: Path) -> None:
        store = RelationStore(tmp_path / "rel")
        store.write([
            _rel("DEU", "FRA", 2015, 100.0),
            _rel("FRA", "DEU", 2015, 80.0),
            _rel("DEU", "ITA", 2015, 50.0),
        ])
        adj = store.adjacency("trades_with", 2015)
        assert adj.loc["DEU", "FRA"] == 100.0
        assert adj.loc["FRA", "DEU"] == 80.0

    def test_reconcile_mode_is_explicit(self, tmp_path: Path) -> None:
        """No default that hides the choice."""
        store = RelationStore(tmp_path / "rel")
        store.write([
            _rel("DEU", "FRA", 2015, 100.0, reported_by=EntityId("DEU")),
            _rel("DEU", "FRA", 2015, 80.0, reported_by=EntityId("FRA")),
        ])
        assert store.adjacency("trades_with", 2015, reconcile="max").loc["DEU", "FRA"] == 100.0
        assert store.adjacency("trades_with", 2015, reconcile="mean").loc["DEU", "FRA"] == 90.0
        with pytest.raises(ValueError, match="unknown reconcile"):
            store.adjacency("trades_with", 2015, reconcile="whatever")

    def test_as_of_excludes_unreleased(self, tmp_path: Path) -> None:
        store = RelationStore(tmp_path / "rel")
        store.write([
            _rel("DEU", "FRA", 2015, 100.0, released_at=date(2016, 6, 1)),
            _rel("DEU", "ITA", 2015, 50.0, released_at=date(2018, 6, 1)),
        ])
        assert len(store.read(as_of=date(2017, 1, 1))) == 1


class TestConcept:
    def test_links_indicators_that_measure_the_same_thing(self) -> None:
        """Without this, cross-source validation cannot run and a search
        treats three measures of GDP as three independent variables."""
        c = Concept(
            id=ConceptId("gdp.nominal"), label="Gross domestic product, nominal",
            layer=Layer.MONETARY, dimension="currency",
        )
        assert c.dimension == "currency"

    def test_requires_an_id(self) -> None:
        with pytest.raises(ValueError, match="requires an id"):
            Concept(id=ConceptId("  "), label="x", layer=Layer.MONETARY, dimension="currency")


class TestCurationTiers:
    def test_proposed_is_not_searchable(self) -> None:
        """Metadata inferred but never checked is exactly what put 22
        mis-scaled indicators into the searchable set."""
        assert not _ind("X", "X", RATIO, CurationTier.PROPOSED).searchable

    def test_validated_and_hand_curated_are_searchable(self) -> None:
        assert _ind("X", "X", RATIO, CurationTier.VALIDATED).searchable
        assert _ind("X", "X", RATIO, CurationTier.CURATED).searchable

    def test_uncurated_is_not_searchable(self) -> None:
        assert not _ind("X", "X", None, CurationTier.UNCURATED).searchable

    def test_record_reports_trustworthiness(self) -> None:
        assert CurationRecord(CurationTier.VALIDATED, "validated:distribution").trustworthy
        assert not CurationRecord(CurationTier.PROPOSED, "proposed:name").trustworthy


class TestCurationChecks:
    def test_catches_a_share_stored_in_basis_points(self) -> None:
        ind = _ind("SH.H2O.SAFE.ZS", "Improved water source (% of population with access)",
                   RATIO, CurationTier.PROPOSED)
        out = check_range_plausible(ind, pd.Series([3200.0, 4400.0, 6600.0, 2900.0]))
        assert not out.passed
        assert "median" in out.detail

    def test_spares_a_correct_share_with_a_fat_tail(self) -> None:
        """Land shares exceed 100 for small territories; judging on the max
        rather than the median would condemn them."""
        ind = _ind("AG.LND.PPAS.ZS", "Permanent pasture (% of land area)",
                   RATIO, CurationTier.PROPOSED)
        assert check_range_plausible(ind, pd.Series([12.0, 30.0, 44.0, 268.0])).passed

    def test_never_flags_real_hyperinflation(self) -> None:
        """Zimbabwe's 2008 money growth really was 7.8e10 percent."""
        ind = _ind("FM.LBL.MQMY.ZG", "Money and quasi money growth (annual %)",
                   RATIO, CurationTier.PROPOSED)
        assert check_range_plausible(ind, pd.Series([5.0, 12.0, 7.8e10])).passed

    def test_catches_negative_counts(self) -> None:
        ind = _ind("POP", "Population, total", Unit("count"), CurationTier.PROPOSED)
        assert not check_sign(ind, pd.Series([100.0, -5.0])).passed

    def test_catches_a_constant_series(self) -> None:
        ind = _ind("X", "X", RATIO, CurationTier.PROPOSED)
        assert not check_variation(ind, pd.Series([1.0] * 50)).passed


class TestPromotionGate:
    def test_a_clean_proposal_is_validated(self) -> None:
        ind = _ind("X", "Something (% of GDP)", RATIO, CurationTier.PROPOSED)
        values = pd.Series([float(v) for v in range(1, 60)])
        tier, outcomes = validate_indicator(ind, values, entities=40)
        assert tier is CurationTier.VALIDATED
        assert all(o.passed for o in outcomes)

    def test_a_failing_proposal_stays_proposed(self) -> None:
        """Never silently corrected: a rescale would fabricate a number
        wearing a plausible unit."""
        ind = _ind("X", "Access to water (% of population)", RATIO, CurationTier.PROPOSED)
        values = pd.Series([3000.0 + v for v in range(60)])
        tier, outcomes = validate_indicator(ind, values, entities=40)
        assert tier is CurationTier.PROPOSED
        assert any(not o.passed for o in outcomes)

    def test_hand_curation_is_not_demoted_by_a_machine(self) -> None:
        """The hand seed is the ground truth the proposer is measured against."""
        ind = _ind("X", "Access to water (% of population)", RATIO, CurationTier.CURATED)
        tier, outcomes = validate_indicator(ind, pd.Series([3000.0] * 60), entities=40)
        assert tier is CurationTier.CURATED
        assert any(not o.passed for o in outcomes)  # but the failure is recorded

    def test_thin_coverage_blocks_promotion(self) -> None:
        ind = _ind("X", "Something (% of GDP)", RATIO, CurationTier.PROPOSED)
        tier, _ = validate_indicator(ind, pd.Series([1.0, 2.0, 3.0]), entities=2)
        assert tier is CurationTier.PROPOSED

    def test_registry_validation_leaves_dataless_indicators_alone(self) -> None:
        """Absence of data is not evidence the metadata is wrong; demoting on
        it would punish breadth."""
        reg = IndicatorRegistry([_ind("NODATA", "x (% of GDP)", RATIO, CurationTier.PROPOSED)])
        df = pd.DataFrame({"indicator": [], "entity": [], "value": []})
        _, report, _ = validate_registry(reg, df)
        assert report.no_data == 1

    def test_demotion_strips_the_unit(self) -> None:
        """Metadata known to be wrong is worse than none: it passes checks it
        never earned."""
        reg = IndicatorRegistry([
            _ind("BAD", "Access to water (% of population)", RATIO, CurationTier.PROPOSED)
        ])
        df = pd.DataFrame({
            "indicator": ["BAD"] * 60,
            "entity": [f"E{i%40:02d}" for i in range(60)],
            "value": [3000.0 + i for i in range(60)],
        })
        updated, _, records = validate_registry(reg, df)
        entry = updated.get("BAD")
        assert entry is not None
        assert entry.curation is CurationTier.PROPOSED
        assert entry.unit is None
        assert "range_plausible" in records["BAD"].checks_failed


class TestNetFlowsMayBeNegative:
    def test_a_net_flow_is_not_flagged(self) -> None:
        """Ethiopia's land-use-change emissions are negative because its
        forests absorbed more CO2 than the country emitted. Flagging that
        would report a real measurement as an error."""
        ind = _ind("OWID.CO2.INCL_LUC", "CO2 emissions including land-use change (Mt)",
                   Unit("mass"), CurationTier.PROPOSED)
        assert check_sign(ind, pd.Series([100.0, -84.5, 20.0])).passed

    def test_a_gross_stock_is_still_flagged(self) -> None:
        ind = _ind("POP", "Population, total", Unit("count"), CurationTier.PROPOSED)
        assert not check_sign(ind, pd.Series([100.0, -5.0])).passed


class TestUnitDeclaredGate:
    """The vicious circle this gate closes: demotion for a unit problem strips
    the unit, and a unit-less indicator then passes every distribution check
    vacuously -- there is nothing left to contradict. 23 indicators re-entered
    the searchable set that way, each carrying exactly the flaw it was demoted
    for, now invisible."""

    def test_a_unitless_indicator_cannot_be_validated(self) -> None:
        ind = _ind("STRIPPED", "Access to electricity (% of population)", None,
                   CurationTier.PROPOSED)
        values = pd.Series([float(v) for v in range(1, 60)])
        tier, outcomes = validate_indicator(ind, values, entities=40)
        assert tier is CurationTier.PROPOSED
        assert any(o.name == "unit_declared" and not o.passed for o in outcomes)

    def test_a_unitless_validated_indicator_is_demoted(self) -> None:
        """The healing pass: indicators already sitting at VALIDATED with no
        unit must come back down when validation re-runs."""
        reg = IndicatorRegistry([
            _ind("HOLE", "Access to electricity (% of population)", None,
                 CurationTier.VALIDATED)
        ])
        df = pd.DataFrame({
            "indicator": ["HOLE"] * 60,
            "entity": [f"E{i%40:02d}" for i in range(60)],
            "value": [float(i) for i in range(60)],
        })
        updated, _, records = validate_registry(reg, df)
        entry = updated.get("HOLE")
        assert entry is not None
        assert entry.curation is CurationTier.PROPOSED
        assert "unit_declared" in records["HOLE"].checks_failed

    def test_searchable_requires_a_unit_independent_of_tier(self) -> None:
        """Belt to the gate's braces: even if a unit-less indicator somehow
        reaches VALIDATED, the search must not accept it -- the dimensional
        filter would have nothing to check."""
        assert not _ind("X", "X", None, CurationTier.VALIDATED).searchable


class TestNetFlowWordBoundaries:
    """The exemption is for the word "net", not the letters. Without
    boundaries the pattern was mangled to match nothing at all, and with naive
    substring matching it would exempt the Internet."""

    def test_internet_is_not_a_net_flow(self) -> None:
        ind = _ind("IT.NET.USER", "Individuals using the Internet, total",
                   Unit("count"), CurationTier.PROPOSED)
        assert not check_sign(ind, pd.Series([100.0, -5.0])).passed

    def test_net_as_a_word_is_exempt(self) -> None:
        ind = _ind("CO2.NET", "Net CO2 emissions (Mt)",
                   Unit("mass"), CurationTier.PROPOSED)
        assert check_sign(ind, pd.Series([100.0, -84.5])).passed


class TestStationarityConsistency:
    """A prior contradicted by the series' own trend is removed, not flipped
    -- and never at the cost of the unit, which it says nothing about."""

    def _frame(self, trend: bool) -> pd.DataFrame:
        rows = []
        for e in range(30):
            for i, yr in enumerate(range(2000, 2020)):
                value = float(i) + e if trend else float((i * 7 + e * 3) % 11)
                rows.append({"indicator": "X", "entity": f"E{e:02d}",
                             "year": yr, "value": value})
        return pd.DataFrame(rows)

    def _ind(self, prior: Stationarity) -> Indicator:
        return Indicator(
            id=IndicatorId("X"), label="Something (% of GDP)",
            layer=Layer.HEALTH, curation=CurationTier.VALIDATED,
            unit=RATIO, aggregation_rule=AggRule.RATE_WEIGHTED,
            stationarity_prior=prior,
        )

    def test_trending_series_contradicts_a_stationary_prior(self) -> None:
        from macrodiscovery.registry.validate import check_stationarity_consistent

        out = check_stationarity_consistent(
            self._ind(Stationarity.TYPICALLY_STATIONARY), self._frame(trend=True)
        )
        assert not out.passed

    def test_matching_prior_passes(self) -> None:
        from macrodiscovery.registry.validate import check_stationarity_consistent

        out = check_stationarity_consistent(
            self._ind(Stationarity.TYPICALLY_TRENDING), self._frame(trend=True)
        )
        assert out.passed

    def test_contradicted_prior_is_reset_not_flipped_and_unit_survives(self) -> None:
        reg = IndicatorRegistry([self._ind(Stationarity.TYPICALLY_STATIONARY)])
        updated, _, records = validate_registry(reg, self._frame(trend=True))
        entry = updated.get("X")
        assert entry is not None
        # The prior is removed -- UNKNOWN, not TYPICALLY_TRENDING.
        assert entry.stationarity_prior is Stationarity.UNKNOWN
        # The unit is untouched, and the tier is not demoted for this.
        assert entry.unit == RATIO
        assert entry.curation is CurationTier.VALIDATED
        assert "stationarity" in records["X"].checks_failed


class TestComtradeHarmonization:
    """Comtrade is the first source producing edges rather than observations."""

    def _harmonizer(self):  # type: ignore[no-untyped-def]
        from macrodiscovery.harmonize.comtrade import ComtradeHarmonizer
        from macrodiscovery.registry.entities import EntityRegistry
        from macrodiscovery.types import Entity, EntityKind

        entities = EntityRegistry([
            Entity(id=EntityId(c), name=c, kind=EntityKind.COUNTRY)
            for c in ("USA", "DEU", "FRA")
        ])
        return ComtradeHarmonizer(entities, {842: "USA", 276: "DEU", 250: "FRA"})

    def _record(self, reporter: int, partner: int, flow: str, value: float):  # type: ignore[no-untyped-def]
        from macrodiscovery.sources.comtrade import ComtradeRecord

        return ComtradeRecord(
            reporter_code=reporter, partner_code=partner, flow_code=flow,
            commodity="TOTAL", year=2022, value_usd=value,
            net_weight_kg=None, is_aggregate=True, estimation_flag=0,
        )

    def _resp(self, tmp_path: Path):  # type: ignore[no-untyped-def]
        from macrodiscovery.sources.cache import RawCache

        return RawCache(tmp_path).put("comtrade", "preview", {"x": 1}, b"{}")

    def test_export_points_from_reporter_to_partner(self, tmp_path: Path) -> None:
        h = self._harmonizer()
        rels = list(h.harmonize(iter([(self._record(842, 276, "X", 1e9), self._resp(tmp_path))])))
        assert (rels[0].source, rels[0].target) == ("USA", "DEU")

    def test_import_is_stored_in_the_direction_of_the_flow(self, tmp_path: Path) -> None:
        """An import reported by the importer is the same physical flow as the
        exporter's export. Storing it the other way round would make any
        network built from a mix of X and M incoherent."""
        h = self._harmonizer()
        rels = list(h.harmonize(iter([(self._record(842, 276, "M", 1e9), self._resp(tmp_path))])))
        assert (rels[0].source, rels[0].target) == ("DEU", "USA")
        assert rels[0].reported_by == "USA"

    def test_world_totals_are_dropped(self, tmp_path: Path) -> None:
        """partnerCode=0 is World. Stored as an edge it would double-count
        every country's trade."""
        h = self._harmonizer()
        rels = list(h.harmonize(iter([(self._record(842, 0, "X", 1e12), self._resp(tmp_path))])))
        assert rels == []
        assert h.stats.world_rows == 1

    def test_unmapped_areas_are_dropped_not_guessed(self, tmp_path: Path) -> None:
        """Mapping an aggregate to something plausible would invent an edge
        that does not exist."""
        h = self._harmonizer()
        rels = list(h.harmonize(iter([(self._record(842, 899, "X", 1e9), self._resp(tmp_path))])))
        assert rels == []
        assert h.stats.unknown_area == 1

    def test_zero_flows_are_absent_not_measured(self, tmp_path: Path) -> None:
        h = self._harmonizer()
        rels = list(h.harmonize(iter([(self._record(842, 276, "X", 0.0), self._resp(tmp_path))])))
        assert rels == []
        assert h.stats.zero_value == 1

    def test_estimation_flag_is_recorded_not_interpreted(self, tmp_path: Path) -> None:
        """Comtrade's legacyEstimationFlag is undocumented in the public API,
        so its raw value is preserved rather than translated into a claim
        about measurement quality."""
        from macrodiscovery.sources.comtrade import ComtradeRecord

        rec = ComtradeRecord(842, 276, "X", "TOTAL", 2022, 1e9, None, True, 4)
        h = self._harmonizer()
        rels = list(h.harmonize(iter([(rec, self._resp(tmp_path))])))
        assert rels[0].flags == frozenset()
        assert "estimation_flag=4" in (rels[0].provenance.source_release or "")


class TestReporterCodeResolution:
    """Comtrade gives several M49 codes per country, and picking the wrong one
    returns an empty response rather than an error."""

    def _source(self, tmp_path: Path, areas):  # type: ignore[no-untyped-def]
        from macrodiscovery.sources.cache import RawCache
        from macrodiscovery.sources.comtrade import ComtradeArea, ComtradeSource

        src = ComtradeSource(RawCache(tmp_path), offline=True)
        src.reporters = lambda **kw: [ComtradeArea(*a) for a in areas]  # type: ignore[method-assign]
        return src

    def test_prefers_the_current_entity_over_a_historical_one(self, tmp_path: Path) -> None:
        """841 is 'USA and Puerto Rico (...1980)'; 842 is 'USA'. Code order
        does not identify the current entity -- the name marker does."""
        src = self._source(tmp_path, [
            (841, "USA and Puerto Rico (...1980)", "USA", False),
            (842, "USA", "USA", False),
        ])
        assert src.reporter_codes()["USA"] == 842

    def test_handles_germany_where_historical_code_is_higher(self, tmp_path: Path) -> None:
        """DEU inverts the USA case: 276 is current, 280 historical. A rule
        based on code order would get exactly one of the two right."""
        src = self._source(tmp_path, [
            (280, "Fed. Rep. of Germany (...1990)", "DEU", False),
            (276, "Germany", "DEU", False),
        ])
        assert src.reporter_codes()["DEU"] == 276

    def test_is_not_the_inverse_of_code_to_iso3(self, tmp_path: Path) -> None:
        """Inverting the merged reporter+partner map silently picks whichever
        code came last, which is how USA resolved to a partner-only 840."""
        src = self._source(tmp_path, [(842, "USA", "USA", False)])
        src.partners = lambda **kw: []  # type: ignore[method-assign]
        inverted = {v: k for k, v in src.code_to_iso3().items()}
        assert src.reporter_codes()["USA"] == 842
        assert inverted["USA"] == 842  # agree here, but only because there is one code

    def test_groups_are_excluded(self, tmp_path: Path) -> None:
        src = self._source(tmp_path, [
            (97, "EU-27", "EUR", True),
            (842, "USA", "USA", False),
        ])
        assert "EUR" not in src.reporter_codes()


class TestDiscrepancyOnSingleDirection:
    def test_returns_an_empty_frame_not_an_error(self, tmp_path: Path) -> None:
        """With only one flow direction ingested no pair has two reporters.
        That is a normal state, not a failure."""
        store = RelationStore(tmp_path / "rel")
        store.write([_rel("DEU", "FRA", 2015, 100.0, reported_by=EntityId("DEU"))])
        out = store.reporting_discrepancy("trades_with", 2015)
        assert out.empty
        assert list(out.columns) == ["source", "target", "low", "high", "ratio"]
