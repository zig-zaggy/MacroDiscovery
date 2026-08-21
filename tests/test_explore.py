"""Tests for the exploratory sweep's decision logic.

The sweep's honesty lives in target selection, pool construction, and how a
validation record is classified -- so those are what get pinned. The full
explore() loop is exercised against the real store by the CLI, not here.
"""

from __future__ import annotations

import pandas as pd

from macrodiscovery.modules.base import CandidateRelationship, Scope
from macrodiscovery.orchestrate.explore import (
    SweepConfig,
    SweepFinding,
    candidate_pool,
    rank_targets,
)
from macrodiscovery.registry.indicators import IndicatorRegistry
from macrodiscovery.types import (
    AggRule,
    CurationTier,
    EntityId,
    Indicator,
    IndicatorId,
    Layer,
    Stationarity,
    Unit,
)
from macrodiscovery.validation.gauntlet import (
    Outcome,
    TestResult as GauntletResult,  # Aliased: pytest must not collect it
    ValidationRecord,
)


def _ind(ident: str, layer: Layer) -> Indicator:
    return Indicator(
        id=IndicatorId(ident), label=ident, layer=layer,
        curation=CurationTier.CURATED, unit=Unit("ratio", None, 0.01),
        aggregation_rule=AggRule.RATE_WEIGHTED,
        stationarity_prior=Stationarity.UNKNOWN,
    )


REGISTRY = IndicatorRegistry([
    _ind("NY.GDP.AAA", Layer.PRODUCTION),
    _ind("NY.GDP.BBB", Layer.PRODUCTION),   # Same family as AAA
    _ind("SP.POP.TOTL", Layer.COMPOSITION),
    _ind("FP.CPI.TOTL", Layer.MONETARY),
    _ind("NE.TRD.GNFS", Layer.TRADE),
    _ind("SL.UEM.TOTL", Layer.INSTITUTIONS),
])

COVERAGE = pd.DataFrame({
    "indicator": ["NY.GDP.AAA", "NY.GDP.BBB", "SP.POP.TOTL", "FP.CPI.TOTL",
                  "NE.TRD.GNFS", "SL.UEM.TOTL", "UNCURATED.X"],
    "entities": [200, 195, 210, 150, 140, 130, 220],
    "years": [23, 23, 23, 23, 23, 23, 23],
    "rows": [4600] * 7,
})


class TestTargetSelection:
    def test_targets_come_from_coverage_not_hand_picking(self) -> None:
        targets = rank_targets(COVERAGE, REGISTRY, SweepConfig(max_targets=3))
        # Best-covered searchable first; UNCURATED.X is excluded despite
        # having the most entities.
        assert targets[0] == "SP.POP.TOTL"
        assert "UNCURATED.X" not in targets

    def test_one_target_per_family(self) -> None:
        targets = rank_targets(COVERAGE, REGISTRY, SweepConfig(max_targets=6))
        assert "NY.GDP.AAA" in targets
        assert "NY.GDP.BBB" not in targets  # Same NY.GDP family

    def test_selection_rotates_across_layers(self) -> None:
        """Coverage alone favours the best-measured domain; the sweep should
        survey the economy, not the census."""
        targets = rank_targets(COVERAGE, REGISTRY, SweepConfig(max_targets=4))
        seen_layers = []
        lookup = {str(i.id): i.layer for i in REGISTRY.searchable()}
        for t in targets:
            seen_layers.append(lookup[t])
        # Four targets from four distinct layers before any layer repeats.
        assert len(set(seen_layers)) == 4

    def test_layer_restriction(self) -> None:
        targets = rank_targets(
            COVERAGE, REGISTRY,
            SweepConfig(layers=(Layer.MONETARY,), max_targets=6),
        )
        assert targets == ["FP.CPI.TOTL"]

    def test_entity_floor(self) -> None:
        targets = rank_targets(
            COVERAGE, REGISTRY, SweepConfig(min_entities=160, max_targets=6)
        )
        assert set(targets) <= {"SP.POP.TOTL", "NY.GDP.AAA"}


class TestCandidatePool:
    def test_pool_is_cross_layer(self) -> None:
        pool = candidate_pool(
            "NY.GDP.AAA", COVERAGE, REGISTRY, SweepConfig(max_candidates=6)
        )
        # No PRODUCTION-layer sibling -- starving the search of the
        # near-tautologies the identity filter exists to catch.
        assert "NY.GDP.BBB" not in pool
        assert "SP.POP.TOTL" in pool

    def test_pool_never_contains_the_target(self) -> None:
        pool = candidate_pool(
            "SP.POP.TOTL", COVERAGE, REGISTRY, SweepConfig(max_candidates=6)
        )
        assert "SP.POP.TOTL" not in pool


class TestGrowthTransforms:
    def _ind(self, ident: str, dimension: str, prior: Stationarity) -> Indicator:
        return Indicator(
            id=IndicatorId(ident), label=ident, layer=Layer.PRODUCTION,
            curation=CurationTier.CURATED, unit=Unit(dimension),
            aggregation_rule=AggRule.FLOW, stationarity_prior=prior,
        )

    def test_trending_magnitudes_become_growth_rates(self) -> None:
        from macrodiscovery.modules.base import Transform
        from macrodiscovery.orchestrate.explore import growth_transforms

        out = growth_transforms({
            "GDP": self._ind("GDP", "currency", Stationarity.TYPICALLY_TRENDING),
        })
        assert out["GDP"] is Transform.LOG_DIFFERENCE

    def test_trending_ratios_are_differenced_not_logged(self) -> None:
        from macrodiscovery.modules.base import Transform
        from macrodiscovery.orchestrate.explore import growth_transforms

        out = growth_transforms({
            "OPEN": self._ind("OPEN", "ratio", Stationarity.TYPICALLY_TRENDING),
        })
        # A ratio can touch zero or run negative; log of either is a dropped
        # row pretending to be a transformation.
        assert out["OPEN"] is Transform.DIFFERENCE

    def test_stationary_rates_stay_in_levels(self) -> None:
        from macrodiscovery.modules.base import Transform
        from macrodiscovery.orchestrate.explore import growth_transforms

        out = growth_transforms({
            "INFL": self._ind("INFL", "ratio", Stationarity.TYPICALLY_STATIONARY),
        })
        assert out["INFL"] is Transform.LEVELS

    def test_measured_trend_overrides_a_stationary_label(self) -> None:
        """Adult mortality: labelled stationary, falls for two decades
        everywhere. The measurement wins; the label is advisory."""
        from macrodiscovery.modules.base import Transform
        from macrodiscovery.orchestrate.explore import growth_transforms

        out = growth_transforms(
            {"MORT": self._ind("MORT", "ratio", Stationarity.TYPICALLY_STATIONARY)},
            measured_trend={"MORT": 0.95},
        )
        assert out["MORT"] is Transform.DIFFERENCE

    def test_weak_measured_trend_leaves_the_label_in_charge(self) -> None:
        from macrodiscovery.modules.base import Transform
        from macrodiscovery.orchestrate.explore import growth_transforms

        out = growth_transforms(
            {"INFL": self._ind("INFL", "ratio", Stationarity.TYPICALLY_STATIONARY)},
            measured_trend={"INFL": 0.3},
        )
        assert out["INFL"] is Transform.LEVELS


class TestClassification:
    def _record(self, results: dict[str, GauntletResult]) -> ValidationRecord:
        candidate = CandidateRelationship(
            statement="Y ~ A", subject=(IndicatorId("Y"), IndicatorId("A")),
            evidence=(), scope=Scope((EntityId("AAA"),), 2000, 2020),
            searched_alternatives=1000,
        )
        record = ValidationRecord(candidate=candidate)
        record.results.update(results)
        return record

    def _passed(self, name: str) -> GauntletResult:
        return GauntletResult(name, Outcome.PASSED, 0.5, 0.1, "passed")

    def _failed(self, name: str) -> GauntletResult:
        return GauntletResult(name, Outcome.FAILED, 0.1, 0.5, "failed")

    def test_clean_sweep_is_a_survivor(self) -> None:
        record = self._record({
            n: self._passed(n)
            for n in ("permutation", "out_of_country", "out_of_time",
                      "benchmark", "bootstrap")
        })
        f = SweepFinding.from_record("Y", "A", 0.5, 100, record, "refute if ...")
        assert f.outcome == "survived"

    def test_benchmark_loss_with_clean_permutation_is_a_near_miss(self) -> None:
        record = self._record({
            "permutation": self._passed("permutation"),
            "out_of_country": self._passed("out_of_country"),
            "out_of_time": self._passed("out_of_time"),
            "benchmark": self._failed("benchmark"),
            "bootstrap": self._passed("bootstrap"),
        })
        f = SweepFinding.from_record("Y", "A", 0.5, 100, record, None)
        assert f.outcome == "near_miss"
        assert f.fatal is not None

    def test_permutation_failure_is_refuted_not_near_miss(self) -> None:
        record = self._record({
            "permutation": self._failed("permutation"),
            "benchmark": self._passed("benchmark"),
        })
        f = SweepFinding.from_record("Y", "A", 0.5, 100, record, None)
        assert f.outcome == "refuted"
        assert "REFUTED" in f.diagnosis or "noise" in f.diagnosis

    def test_failing_the_only_runnable_holdout_is_fatal(self) -> None:
        """A failed country holdout plus an inconclusive time holdout used to
        read as survival: an absent test counted in the candidate's favour."""
        from macrodiscovery.validation.gauntlet import Outcome as O
        from macrodiscovery.validation.gauntlet import TestResult as R

        record = self._record({
            "permutation": self._passed("permutation"),
            "out_of_country": self._failed("out_of_country"),
            "out_of_time": R("out_of_time", O.INCONCLUSIVE, None, None,
                             "only 1 periods"),
            "benchmark": self._passed("benchmark"),
            "bootstrap": self._passed("bootstrap"),
        })
        assert record.fatal_failure is not None
        f = SweepFinding.from_record("Y", "A", 0.5, 100, record, None)
        assert f.outcome != "survived"

    def test_one_failed_one_passed_holdout_stays_informative(self) -> None:
        record = self._record({
            "permutation": self._passed("permutation"),
            "out_of_country": self._failed("out_of_country"),
            "out_of_time": self._passed("out_of_time"),
            "benchmark": self._passed("benchmark"),
            "bootstrap": self._passed("bootstrap"),
        })
        assert record.fatal_failure is None
