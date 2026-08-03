"""Tests for data-quality profiling.

The ratio-scaling check is the delicate one. It must catch a series stored in
basis points while labelled as a percentage, without condemning a correct
series that has a fat tail, and without ever "correcting" real hyperinflation.
"""

from __future__ import annotations

from datetime import UTC, date, datetime

import pandas as pd
import pytest

from macrodiscovery.eda import (
    Finding,
    check_constant_series,
    check_impossible_values,
    check_ratio_scaling,
    check_unit_consistency,
    check_year_anomalies,
    survivor_curve,
)
from macrodiscovery.registry.indicators import IndicatorRegistry
from macrodiscovery.types import (
    AggRule,
    CurationTier,
    Indicator,
    IndicatorId,
    Layer,
    Stationarity,
    Unit,
)

RATIO = Unit("ratio", None, 0.01)


def _registry(*entries: tuple[str, str]) -> IndicatorRegistry:
    return IndicatorRegistry(
        Indicator(
            id=IndicatorId(ident),
            label=label,
            layer=Layer.HEALTH,
            curation=CurationTier.CURATED,
            unit=RATIO,
            aggregation_rule=AggRule.RATE_WEIGHTED,
            stationarity_prior=Stationarity.TYPICALLY_STATIONARY,
        )
        for ident, label in entries
    )


def _frame(indicator: str, values: list[float], dimension: str = "ratio") -> pd.DataFrame:
    return pd.DataFrame(
        {
            "entity": [f"E{i:03d}" for i in range(len(values))],
            "indicator": indicator,
            "year": 2000,
            "frequency": "A",
            "value": values,
            "unit_dimension": dimension,
            "unit_currency": None,
            "unit_basis": None,
            "unit_scale": 0.01,
            "flags": "",
            "released_at": "2021-01-01",
            "prov_source": "worldbank",
        }
    )


class TestRatioScaling:
    def test_catches_systematic_mis_scaling(self) -> None:
        """SH.H2O.SAFE.ZS is stored in basis points: a median of 3,200 for a
        share of a population is not a share."""
        reg = _registry(("SH.H2O.SAFE.ZS", "Improved water source (% of population with access)"))
        df = _frame("SH.H2O.SAFE.ZS", [3200.0, 4400.0, 6600.0, 2900.0, 5100.0])
        found = check_ratio_scaling(df, reg)
        assert len(found) == 1
        assert found[0].kind == "ratio-scale-mismatch"
        assert found[0].severity == "high"

    def test_spares_a_correct_series_with_a_fat_tail(self) -> None:
        """Land shares legitimately exceed 100 for small territories. Judging
        on the maximum rather than the median would condemn this."""
        reg = _registry(("AG.LND.PPAS.ZS", "Permanent pasture (% of land area)"))
        df = _frame("AG.LND.PPAS.ZS", [12.0, 30.0, 44.0, 60.0, 268.0])
        assert check_ratio_scaling(df, reg) == []

    def test_never_flags_real_hyperinflation(self) -> None:
        """Zimbabwe's 2008 money growth really was 7.8e10 percent. A check that
        'fixed' that would be destroying a true observation."""
        reg = _registry(("FM.LBL.MQMY.ZG", "Money and quasi money growth (annual %)"))
        df = _frame("FM.LBL.MQMY.ZG", [5.0, 12.0, 78_144_390_503.0])
        assert check_ratio_scaling(df, reg) == []

    def test_ignores_indicators_that_are_not_bounded_shares(self) -> None:
        """An exchange rate is not a percentage, whatever its dimension says.
        Those need a human, not a rule."""
        reg = _registry(("PA.NUS.FCRF", "Official exchange rate (LCU per US$)"))
        df = _frame("PA.NUS.FCRF", [1.0, 500.0, 6_723_052_073.0])
        assert check_ratio_scaling(df, reg) == []


class TestImpossibleValues:
    def test_negative_count(self) -> None:
        df = _frame("SP.POP.TOTL", [-5.0, 100.0], dimension="count")
        found = check_impossible_values(df)
        assert any(f.kind == "negative-count" for f in found)

    def test_negative_physical_quantity(self) -> None:
        df = _frame("EN.CO2", [-3.0, 10.0], dimension="mass")
        found = check_impossible_values(df)
        assert any(f.kind == "negative-physical" for f in found)


class TestUnitConsistency:
    def test_one_indicator_two_units_is_flagged(self) -> None:
        """Two units on one indicator means some values are off by a scale
        factor, and nothing downstream would notice."""
        a = _frame("X", [1.0, 2.0])
        b = _frame("X", [3.0])
        b["unit_scale"] = 1.0
        found = check_unit_consistency(pd.concat([a, b], ignore_index=True))
        assert len(found) == 1
        assert found[0].severity == "high"

    def test_consistent_units_pass(self) -> None:
        assert check_unit_consistency(_frame("X", [1.0, 2.0, 3.0])) == []


class TestConstantSeries:
    def test_flags_a_series_with_no_variation(self) -> None:
        """A constant series carries no information but correlates happily
        with anything else that is constant."""
        df = pd.concat(
            [_frame("X", [5.0] * 6).assign(entity="USA", year=range(2000, 2006))],
            ignore_index=True,
        )
        found = check_constant_series(df)
        assert any(f.kind == "constant-series" for f in found)


class TestYearAnomalies:
    def test_future_periods_flagged(self) -> None:
        df = _frame("X", [1.0, 2.0])
        df["year"] = [2030, 2031]
        found = check_year_anomalies(df, current_year=2026)
        assert any(f.kind == "future-period" for f in found)


class TestSurvivorCurve:
    def test_shows_where_the_panel_collapses(self) -> None:
        """The concrete form of the unbalanced-panel problem: which added
        variable costs the sample."""
        rows = []
        for ind, entities in (("A", ["USA", "BRA", "DEU"]), ("B", ["USA", "BRA"]), ("C", ["USA"])):
            for e in entities:
                rows.append({"entity": e, "indicator": ind, "year": 2000, "value": 1.0})
        df = pd.DataFrame(rows)
        curve = survivor_curve(df, ["A", "B", "C"])
        assert list(curve["entities_with_all"]) == [3, 2, 1]


def test_finding_renders_readably() -> None:
    f = Finding("kind", "high", "SUBJ", "detail here", 42)
    assert "HIGH" in str(f) and "SUBJ" in str(f) and "42" in str(f)
