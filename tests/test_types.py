"""Tests for the core domain types.

These enforce design invariants from `docs/specs/data-model.md`, not just code
behaviour: the constraints they check are the ones that keep bad data from
silently reaching analysis.
"""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from macrodiscovery.types import (
    AggRule,
    CurationTier,
    Entity,
    EntityId,
    EntityKind,
    Frequency,
    Indicator,
    IndicatorId,
    Layer,
    Observation,
    Period,
    Provenance,
    SourceId,
    Uncertainty,
    UncertaintyKind,
    Unit,
)

PROV = Provenance(
    source=SourceId("test"),
    source_series="X",
    retrieved_at=datetime(2026, 1, 1, tzinfo=UTC),
    request_fingerprint="abc",
    raw_cache_ref="test/abc",
)


class TestPeriod:
    def test_annual_rejects_subperiod(self) -> None:
        with pytest.raises(ValueError, match="must not carry a subperiod"):
            Period(2020, Frequency.ANNUAL, 2)

    def test_quarterly_requires_subperiod(self) -> None:
        with pytest.raises(ValueError, match="require a subperiod"):
            Period(2020, Frequency.QUARTERLY)

    def test_quarter_range_enforced(self) -> None:
        with pytest.raises(ValueError, match="out of range"):
            Period(2020, Frequency.QUARTERLY, 5)
        Period(2020, Frequency.QUARTERLY, 4)  # valid

    def test_month_range_enforced(self) -> None:
        Period(2020, Frequency.MONTHLY, 12)
        with pytest.raises(ValueError, match="out of range"):
            Period(2020, Frequency.MONTHLY, 13)

    def test_str(self) -> None:
        assert str(Period.annual(2020)) == "2020"
        assert str(Period(2020, Frequency.QUARTERLY, 3)) == "2020Q3"


class TestObservation:
    def test_rejects_nan(self) -> None:
        """A missing measurement is the absence of an Observation, not a NaN."""
        with pytest.raises(ValueError, match="must not be NaN"):
            Observation(
                entity=EntityId("BRA"),
                indicator=IndicatorId("X"),
                period=Period.annual(2020),
                value=float("nan"),
                unit=Unit("currency"),
                provenance=PROV,
            )

    def test_is_frozen(self) -> None:
        obs = Observation(
            entity=EntityId("BRA"),
            indicator=IndicatorId("X"),
            period=Period.annual(2020),
            value=1.0,
            unit=Unit("currency"),
            provenance=PROV,
        )
        with pytest.raises(AttributeError):
            obs.value = 2.0  # type: ignore[misc]

    def test_uncertainty_optional(self) -> None:
        obs = Observation(
            entity=EntityId("BRA"),
            indicator=IndicatorId("X"),
            period=Period.annual(2020),
            value=1.0,
            unit=Unit("ratio"),
            provenance=PROV,
            uncertainty=Uncertainty(0.8, 1.2, UncertaintyKind.CREDIBLE_95),
        )
        assert obs.uncertainty is not None
        assert obs.uncertainty.lower == 0.8

    def test_uncertainty_bounds_ordered(self) -> None:
        with pytest.raises(ValueError, match="exceeds upper"):
            Uncertainty(2.0, 1.0, UncertaintyKind.CONFIDENCE_95)


class TestIndicator:
    def test_curated_requires_metadata(self) -> None:
        """The tiering only means something if CURATED is actually enforced."""
        with pytest.raises(ValueError, match="missing required metadata"):
            Indicator(
                id=IndicatorId("X"),
                label="X",
                layer=Layer.MONETARY,
                curation=CurationTier.CURATED,
            )

    def test_uncurated_allows_missing_metadata(self) -> None:
        ind = Indicator(id=IndicatorId("X"), label="X", layer=Layer.MONETARY)
        assert ind.curation is CurationTier.UNCURATED
        assert not ind.searchable

    def test_curated_is_searchable(self) -> None:
        ind = Indicator(
            id=IndicatorId("X"),
            label="X",
            layer=Layer.MONETARY,
            curation=CurationTier.CURATED,
            unit=Unit("currency"),
            aggregation_rule=AggRule.FLOW,
        )
        assert ind.searchable


class TestEntity:
    def test_rejects_bad_code(self) -> None:
        with pytest.raises(ValueError, match="3-letter uppercase"):
            Entity(id=EntityId("br"), name="Brazil", kind=EntityKind.COUNTRY)

    def test_validity_interval(self) -> None:
        from datetime import date

        ussr = Entity(
            id=EntityId("SUN"),
            name="USSR",
            kind=EntityKind.HISTORICAL,
            valid_to=date(1991, 12, 26),
        )
        assert ussr.existed_during(Period.annual(1985))
        assert not ussr.existed_during(Period.annual(1995))
