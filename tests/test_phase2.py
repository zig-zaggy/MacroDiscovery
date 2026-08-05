"""Tests for the hypothesis engine and the validation gauntlet.

The planted-spurious fixtures matter more than the planted-real ones. A
discovery framework that finds true relationships but also reports noise is
worse than useless, so the tests that assert the gauntlet REJECTS things are
the load-bearing ones here.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from macrodiscovery.modules.base import (
    CandidateRelationship,
    Evidence,
    GraphSlice,
    Hypothesis,
    RunContext,
    RunProvenance,
    Scope,
)
from macrodiscovery.modules.symbolic.backends import SearchSpec, pareto_front
from macrodiscovery.modules.symbolic.engine import EngineConfig, HypothesisEngine
from macrodiscovery.modules.symbolic.expression import (
    Dim,
    DimensionError,
    Node,
    identity_conflict,
    infer_dimension,
    is_dimensionally_valid,
)
from macrodiscovery.types import (
    AggRule,
    CurationTier,
    EntityId,
    Identity,
    Indicator,
    IndicatorId,
    Layer,
    Stationarity,
    Unit,
)
from macrodiscovery.validation.gauntlet import (
    Outcome,
    benchmark,
    out_of_country,
    out_of_time,
    permutation,
    promote,
    refutation_for,
    run_gauntlet,
)

USD = Unit("currency", "USD", 1.0, "current")
PEOPLE = Unit("count")
PER_CAP = Unit("currency/person", "USD", 1.0, "current")
RATIO = Unit("ratio", None, 0.01)


def _ind(ident: str, unit: Unit, *, identities=(), derived=()) -> Indicator:
    return Indicator(
        id=IndicatorId(ident), label=ident, layer=Layer.MONETARY,
        curation=CurationTier.CURATED, unit=unit,
        aggregation_rule=AggRule.FLOW, stationarity_prior=Stationarity.TYPICALLY_TRENDING,
        identities=identities, derived_from=derived,
    )


def _slice(panel: pd.DataFrame, meta: dict[str, Indicator]) -> GraphSlice:
    years = panel.index.get_level_values("year")
    return GraphSlice(
        panel=panel,
        indicators={IndicatorId(k): v for k, v in meta.items()},
        dataset_version="test",
        scope=Scope(
            entities=tuple(EntityId(e) for e in sorted(set(panel.index.get_level_values("entity")))),
            year_min=int(years.min()), year_max=int(years.max()),
        ),
    )


def _panel(data: dict[str, np.ndarray], n_ent: int, n_yr: int) -> pd.DataFrame:
    idx = pd.MultiIndex.from_product(
        [[f"E{i:02d}" for i in range(n_ent)], range(2000, 2000 + n_yr)],
        names=["entity", "year"],
    )
    return pd.DataFrame(data, index=idx)


# --- dimensional analysis ---------------------------------------------


class TestDimensions:
    def test_parses_compound_dimensions(self) -> None:
        d = Dim.parse("currency/person")
        assert d.as_dict() == {"currency": 1.0, "person": -1.0}

    def test_ratio_and_index_are_dimensionless(self) -> None:
        assert Dim.parse("ratio").dimensionless
        assert Dim.parse("index").dimensionless

    def test_division_yields_the_right_compound(self) -> None:
        """GDP / population must be commensurable with GDP per capita."""
        assert Dim.parse("currency") / Dim.parse("count") == Dim.parse("currency/count")

    def test_rejects_adding_incompatible_dimensions(self) -> None:
        """A currency amount plus a percentage is meaningless however well it fits."""
        tree = Node.binop("+", Node.var("gdp"), Node.var("infl"))
        dims = {"gdp": Dim.parse("currency"), "infl": Dim.parse("ratio")}
        with pytest.raises(DimensionError, match="cannot add/subtract"):
            infer_dimension(tree, dims)

    def test_allows_adding_like_dimensions(self) -> None:
        tree = Node.binop("+", Node.var("a"), Node.var("b"))
        dims = {"a": Dim.parse("currency"), "b": Dim.parse("currency")}
        assert infer_dimension(tree, dims) == Dim.parse("currency")

    def test_log_requires_a_dimensionless_argument(self) -> None:
        """log of a dollar amount is undefined, whatever a fitter reports."""
        tree = Node.unop("log", Node.var("gdp"))
        with pytest.raises(DimensionError, match="dimensionless"):
            infer_dimension(tree, {"gdp": Dim.parse("currency")})

    def test_target_commensurability_is_checked(self) -> None:
        tree = Node.binop("/", Node.var("gdp"), Node.var("pop"))
        dims = {"gdp": Dim.parse("currency"), "pop": Dim.parse("count")}
        ok, _ = is_dimensionally_valid(tree, dims, Dim.parse("currency/count"))
        assert ok
        strict, why = is_dimensionally_valid(
            tree, dims, Dim.parse("currency"), allow_scale_constant=False
        )
        assert not strict and "dimension" in why

    def test_a_fitted_constant_may_carry_dimension(self) -> None:
        """CO2 per capita relates to energy per capita through a carbon-
        intensity coefficient of mass/energy. Insisting every constant be
        dimensionless makes real physical laws unexpressible."""
        tree = Node.var("energy")
        dims = {"energy": Dim.parse("energy/person")}
        ok, _ = is_dimensionally_valid(tree, dims, Dim.parse("mass/person"))
        assert ok

    def test_internal_incoherence_is_still_rejected(self) -> None:
        """One scale factor cannot reconcile a sum of unlike terms, so
        allowing dimensioned constants must not weaken the real check."""
        tree = Node.binop("+", Node.var("gdp"), Node.var("infl"))
        dims = {"gdp": Dim.parse("currency"), "infl": Dim.parse("ratio")}
        ok, why = is_dimensionally_valid(tree, dims, Dim.parse("currency"))
        assert not ok and "cannot add/subtract" in why


class TestIdentityFiltering:
    def test_rejects_an_accounting_identity(self) -> None:
        """Rediscovering Y = C + I + G + NX is a null result that looks like a triumph."""
        ident = Identity(
            expression="GDP = C + I",
            components=(IndicatorId("GDP"), IndicatorId("C"), IndicatorId("I")),
        )
        reg = {"GDP": _ind("GDP", USD, identities=(ident,)), "C": _ind("C", USD)}
        why = identity_conflict(IndicatorId("GDP"), {"C"}, reg.get)
        assert "definitionally linked" in why

    def test_rejects_circular_derivation(self) -> None:
        """Per-capita GDP must not be 'predicted' by GDP and population."""
        reg = {
            "GDPPC": _ind("GDPPC", PER_CAP, derived=(IndicatorId("GDP"), IndicatorId("POP"))),
            "GDP": _ind("GDP", USD),
        }
        assert "computed from" in identity_conflict(IndicatorId("GDPPC"), {"GDP"}, reg.get)

    def test_rejects_reverse_circularity(self) -> None:
        """...and GDP must not be predicted by something derived from it."""
        reg = {
            "GDP": _ind("GDP", USD),
            "GDPPC": _ind("GDPPC", PER_CAP, derived=(IndicatorId("GDP"),)),
        }
        assert "computed from" in identity_conflict(IndicatorId("GDP"), {"GDPPC"}, reg.get)

    def test_permits_unrelated_indicators(self) -> None:
        reg = {"GDP": _ind("GDP", USD), "CO2": _ind("CO2", Unit("mass"))}
        assert identity_conflict(IndicatorId("GDP"), {"CO2"}, reg.get) == ""


# --- the engine -------------------------------------------------------


class TestEngineFindsPlantedRelationships:
    def test_recovers_a_planted_ratio(self) -> None:
        """y = a / b, planted exactly. The engine should find it."""
        rng = np.random.default_rng(0)
        a = rng.uniform(10, 100, 400)
        b = rng.uniform(1, 10, 400)
        panel = _panel({"Y": a / b, "A": a, "B": b}, 20, 20)
        meta = {"Y": _ind("Y", Unit("currency/count")), "A": _ind("A", USD), "B": _ind("B", PEOPLE)}

        engine = HypothesisEngine(EngineConfig(
            target=IndicatorId("Y"), candidates=(IndicatorId("A"), IndicatorId("B")),
            backend="exhaustive",
        ))
        result = engine.run(_slice(panel, meta), RunContext(seed=0))
        assert not result.failed
        assert result.evidence
        best = max(result.evidence, key=lambda e: e.detail["r2_in_sample"])
        assert best.detail["r2_in_sample"] > 0.99
        assert "/" in best.detail["expression"]

    def test_records_the_search_size(self) -> None:
        """searched_alternatives must travel with the result: a relationship
        chosen from a million candidates is not one chosen from ten."""
        rng = np.random.default_rng(1)
        panel = _panel({"Y": rng.normal(size=200), "A": rng.normal(size=200)}, 10, 20)
        meta = {"Y": _ind("Y", USD), "A": _ind("A", USD)}
        engine = HypothesisEngine(EngineConfig(
            target=IndicatorId("Y"), candidates=(IndicatorId("A"),), backend="exhaustive",
        ))
        result = engine.run(_slice(panel, meta), RunContext(seed=0))
        assert result.searched_alternatives > 0

    def test_explain_is_reviewable_prose(self) -> None:
        rng = np.random.default_rng(2)
        a = rng.uniform(1, 50, 300)
        panel = _panel({"Y": a * 2, "A": a}, 15, 20)
        meta = {"Y": _ind("Y", USD), "A": _ind("A", USD)}
        engine = HypothesisEngine(EngineConfig(
            target=IndicatorId("Y"), candidates=(IndicatorId("A"),), backend="exhaustive",
        ))
        result = engine.run(_slice(panel, meta), RunContext(seed=0))
        text = engine.explain(result.evidence[0])
        assert "SCREENING ONLY" in text
        assert "not a finding" in text
        assert "Searched:" in text

    def test_identity_linked_variables_are_excluded_before_fitting(self) -> None:
        """The filter must run before fit, not after: a spectacular result is
        argued past far too easily."""
        rng = np.random.default_rng(3)
        c = rng.uniform(10, 100, 300)
        ident = Identity("GDP = C", (IndicatorId("GDP"), IndicatorId("C")))
        panel = _panel({"GDP": c, "C": c}, 15, 20)
        meta = {"GDP": _ind("GDP", USD, identities=(ident,)), "C": _ind("C", USD)}
        engine = HypothesisEngine(EngineConfig(
            target=IndicatorId("GDP"), candidates=(IndicatorId("C"),), backend="exhaustive",
        ))
        result = engine.run(_slice(panel, meta), RunContext(seed=0))
        assert result.failed
        assert "identity" in result.failed

    def test_dimensionally_incoherent_forms_are_not_returned(self) -> None:
        rng = np.random.default_rng(4)
        panel = _panel({
            "Y": rng.uniform(1, 10, 300), "A": rng.uniform(1, 10, 300),
            "R": rng.uniform(0, 1, 300),
        }, 15, 20)
        meta = {"Y": _ind("Y", USD), "A": _ind("A", USD), "R": _ind("R", RATIO)}
        engine = HypothesisEngine(EngineConfig(
            target=IndicatorId("Y"),
            candidates=(IndicatorId("A"), IndicatorId("R")),
            backend="exhaustive",
        ))
        result = engine.run(_slice(panel, meta), RunContext(seed=0))
        for e in result.evidence:
            expr = e.detail["expression"]
            assert not ("A + R" in expr or "R + A" in expr), f"incoherent form survived: {expr}"


# --- the gauntlet -----------------------------------------------------


def _candidate_from(evidence: Evidence, searched: int = 1000) -> CandidateRelationship:
    return CandidateRelationship(
        statement=evidence.claim, subject=evidence.subject,
        evidence=(evidence,), scope=evidence.scope, searched_alternatives=searched,
    )


class TestGauntletRejectsNoise:
    """The load-bearing tests: spurious candidates must not survive."""

    def test_permutation_rejects_pure_noise(self) -> None:
        rng = np.random.default_rng(10)
        panel = _panel({"Y": rng.normal(size=600), "A": rng.normal(size=600)}, 30, 20)
        tree = Node.var("A")
        r = permutation(tree, panel, "Y", ["A"], n=200, seed=0, searched=1000)
        assert r.outcome is Outcome.FAILED

    def test_permutation_accepts_a_strong_real_relationship(self) -> None:
        rng = np.random.default_rng(11)
        a = rng.normal(size=600)
        panel = _panel({"Y": a * 3 + rng.normal(scale=0.1, size=600), "A": a}, 30, 20)
        r = permutation(Node.var("A"), panel, "Y", ["A"], n=200, seed=0, searched=1000)
        assert r.outcome is Outcome.PASSED

    def test_search_size_raises_the_bar(self) -> None:
        """A candidate chosen as best-of-a-million faces a higher null than one
        chosen as best-of-ten. Ignoring that is how noise gets published."""
        rng = np.random.default_rng(12)
        a = rng.normal(size=400)
        panel = _panel({"Y": a * 0.35 + rng.normal(size=400), "A": a}, 20, 20)
        small = permutation(Node.var("A"), panel, "Y", ["A"], n=300, seed=0, searched=1)
        large = permutation(Node.var("A"), panel, "Y", ["A"], n=300, seed=0, searched=10**7)
        assert large.baseline is not None and small.baseline is not None
        assert large.baseline > small.baseline

    def test_out_of_country_catches_a_relationship_true_in_one_block(self) -> None:
        """A relationship holding in some countries and not others should not
        pass as general."""
        rng = np.random.default_rng(13)
        rows, idx = [], []
        for i in range(40):
            for yr in range(2000, 2020):
                a = rng.uniform(1, 10)
                # Real only for the first ten entities.
                y = a * 5 if i < 10 else rng.uniform(1, 50)
                rows.append({"Y": y, "A": a})
                idx.append((f"E{i:02d}", yr))
        panel = pd.DataFrame(rows, index=pd.MultiIndex.from_tuples(idx, names=["entity", "year"]))
        r = out_of_country(Node.binop("*", Node.var("A"), Node.const(5.0)),
                           panel, "Y", ["A"], seed=0, blocks=4)
        assert r.outcome is Outcome.FAILED

    def test_benchmark_rejects_what_a_random_walk_already_explains(self) -> None:
        """Many macro series are near-random-walks that any smooth function
        tracks. The question is whether it beats what we had."""
        rng = np.random.default_rng(14)
        rows, idx = [], []
        for i in range(20):
            level = 100.0
            for yr in range(2000, 2025):
                level += rng.normal(scale=1.0)
                rows.append({"Y": level, "A": rng.normal()})
                idx.append((f"E{i:02d}", yr))
        panel = pd.DataFrame(rows, index=pd.MultiIndex.from_tuples(idx, names=["entity", "year"]))
        r = benchmark(Node.var("A"), panel, "Y", ["A"])
        assert r.outcome is Outcome.FAILED
        assert "random_walk" in str(r.detail["baselines"])

    def test_out_of_time_reports_forward_not_random_holdout(self) -> None:
        rng = np.random.default_rng(15)
        panel = _panel({"Y": rng.normal(size=500), "A": rng.normal(size=500)}, 25, 20)
        r = out_of_time(Node.var("A"), panel, "Y", ["A"])
        assert r.detail["cutoff_year"] >= 2013  # forward split, not interleaved


class TestSympyTranslation:
    """The PySR bridge: sympy expressions -> backend-independent trees.

    Refusal beats approximation throughout -- a silently mistranslated
    expression would be VALIDATED as something it is not.
    """

    def _walk(self, text: str, variables: set[str]):  # type: ignore[no-untyped-def]
        sympy = pytest.importorskip("sympy")
        from macrodiscovery.modules.symbolic.backends import _parse_sympy

        return _parse_sympy(sympy.sympify(text), variables)

    def test_sqrt_arrives_as_a_power_and_translates(self) -> None:
        tree = self._walk("sqrt(A)", {"A"})
        assert tree is not None and "sqrt" in str(tree)

    def test_division_via_negative_power(self) -> None:
        tree = self._walk("A/B", {"A", "B"})
        assert tree is not None
        env = {"A": np.array([6.0]), "B": np.array([3.0])}
        assert tree.evaluate(env)[0] == pytest.approx(2.0)

    def test_small_integer_powers_unroll(self) -> None:
        tree = self._walk("A**2", {"A"})
        assert tree is not None
        assert tree.evaluate({"A": np.array([3.0])})[0] == pytest.approx(9.0)

    def test_unknown_symbols_are_refused_not_guessed(self) -> None:
        assert self._walk("A + STRANGER", {"A"}) is None

    def test_exotic_powers_are_refused(self) -> None:
        assert self._walk("A**(2/3)", {"A"}) is None


class TestGauntletHoldsOutHonestly:
    """Regression tests for coefficient leakage and the panel-blind null.

    Every test that claims a holdout must refit the affine coefficients on the
    training side only, and the permutation null must respect the panel's
    dependence structure -- an i.i.d. shuffle of trending data produces a null
    near zero that two unrelated random walks comfortably beat."""

    def test_two_independent_random_walks_fail_permutation(self) -> None:
        """The spurious-regression classic. Y and A are independent driftful
        random walks per entity; both trend, so they correlate pooled. The
        entity-relabel null keeps every series' trend while breaking the
        pairing, so the observed fit is just another draw from the null and
        must not pass."""
        rng = np.random.default_rng(30)
        n_ent, n_yr = 30, 20
        y = np.concatenate(
            [np.cumsum(1.0 + rng.normal(size=n_yr)) for _ in range(n_ent)]
        )
        a = np.concatenate(
            [np.cumsum(1.0 + rng.normal(size=n_yr)) for _ in range(n_ent)]
        )
        panel = _panel({"Y": y, "A": a}, n_ent, n_yr)
        r = permutation(Node.var("A"), panel, "Y", ["A"], n=200, seed=0, searched=1000)
        assert r.detail["null_kind"] == "entity_relabel"
        assert r.outcome is Outcome.FAILED

    def test_a_real_relationship_survives_the_entity_null(self) -> None:
        """The stricter null must not become a bar nothing clears: a genuine
        cross-entity relationship still passes."""
        rng = np.random.default_rng(31)
        a = rng.normal(size=600)
        panel = _panel({"Y": a * 3 + rng.normal(scale=0.1, size=600), "A": a}, 30, 20)
        r = permutation(Node.var("A"), panel, "Y", ["A"], n=200, seed=0, searched=1000)
        assert r.detail["null_kind"] == "entity_relabel"
        assert r.outcome is Outcome.PASSED

    def test_small_panels_fall_back_to_iid_and_say_so(self) -> None:
        """Too few entities to relabel is recorded, not silent: the weaker
        null is part of the result's meaning."""
        rng = np.random.default_rng(32)
        panel = _panel({"Y": rng.normal(size=100), "A": rng.normal(size=100)}, 5, 20)
        r = permutation(Node.var("A"), panel, "Y", ["A"], n=100, seed=0)
        assert r.detail["null_kind"] == "iid_shuffle_fallback"

    def test_holdouts_record_the_refit_caveat(self) -> None:
        """"Form selected in-sample" is the honest residual of refitting only
        the coefficients; it must survive in the result, not just in prose."""
        rng = np.random.default_rng(33)
        a = rng.normal(size=600)
        panel = _panel({"Y": 3 * a + rng.normal(scale=0.1, size=600), "A": a}, 30, 20)
        c = out_of_country(Node.var("A"), panel, "Y", ["A"], seed=0)
        t = out_of_time(Node.var("A"), panel, "Y", ["A"])
        assert "refit" in str(c.detail["note"])
        assert "refit" in str(t.detail["note"])

    def test_out_of_time_refits_on_the_early_period_only(self) -> None:
        """A relationship whose scale flips between the periods must not be
        rescued by coefficients that saw the late years."""
        rng = np.random.default_rng(34)
        rows, idx = [], []
        for i in range(30):
            for yr in range(2000, 2020):
                a = rng.uniform(1, 10)
                # Positive early, negative late: refit-on-early scores the
                # late period with the early sign and fails; full-panel
                # coefficients would split the difference and hide it.
                y = a * (4.0 if yr < 2014 else -4.0) + rng.normal(scale=0.2)
                rows.append({"Y": y, "A": a})
                idx.append((f"E{i:02d}", yr))
        panel = pd.DataFrame(
            rows, index=pd.MultiIndex.from_tuples(idx, names=["entity", "year"])
        )
        r = out_of_time(Node.var("A"), panel, "Y", ["A"])
        assert r.outcome is Outcome.FAILED


class TestValidationRecord:
    def _noise_record(self):  # type: ignore[no-untyped-def]
        rng = np.random.default_rng(20)
        panel = _panel({"Y": rng.normal(size=600), "A": rng.normal(size=600)}, 30, 20)
        meta = {"Y": _ind("Y", USD), "A": _ind("A", USD)}
        ev = Evidence(
            kind="functional_form", claim="Y ~ A", subject=(IndicatorId("Y"), IndicatorId("A")),
            support=0.01, scope=Scope((EntityId("E00"),), 2000, 2019),
            provenance=RunProvenance("symbolic_regression", "0.1.0", "test", 0),
            detail={"tree": Node.var("A").to_dict(), "expression": "A",
                    "searched_alternatives": 5000},
        )
        return run_gauntlet(_candidate_from(ev, 5000), _slice(panel, meta), permutations=200)

    def test_noise_is_marked_refuted(self) -> None:
        rec = self._noise_record()
        assert rec.fatal_failure is not None
        assert "REFUTED" in rec.diagnosis()

    def test_promotion_refuses_a_fatal_failure(self) -> None:
        """The gauntlet is not advisory."""
        rec = self._noise_record()
        assert promote(rec.candidate, rec, "some condition") is None

    def test_skipped_tests_are_recorded_not_omitted(self) -> None:
        """An absent test must never read as a passed one."""
        rec = self._noise_record()
        assert rec.results["alternative_source"].outcome is Outcome.SKIPPED
        assert rec.results["expert_review"].outcome is Outcome.SKIPPED

    def test_has_no_aggregate_score(self) -> None:
        """A single number would be gamed by the cheapest test to pass and
        would hide the pattern, which is the informative part."""
        rec = self._noise_record()
        assert not hasattr(rec, "score")
        assert not hasattr(rec, "confidence")


class TestHypothesisConstruction:
    def test_requires_a_refutation_condition(self) -> None:
        ev = Evidence(
            kind="functional_form", claim="x", subject=(IndicatorId("Y"),), support=0.5,
            scope=Scope((), 2000, 2020),
            provenance=RunProvenance("m", "1", "d", 0), detail={},
        )
        cand = _candidate_from(ev)
        with pytest.raises(ValueError, match="refutation condition"):
            Hypothesis("x", (ev,), object(), "   ", cand.scope)

    def test_requires_a_validation_record(self) -> None:
        ev = Evidence(
            kind="functional_form", claim="x", subject=(IndicatorId("Y"),), support=0.5,
            scope=Scope((), 2000, 2020),
            provenance=RunProvenance("m", "1", "d", 0), detail={},
        )
        with pytest.raises(ValueError, match="ValidationRecord"):
            Hypothesis("x", (ev,), None, "would fail if X", Scope((), 2000, 2020))

    def test_refutation_text_is_specific(self) -> None:
        ev = Evidence(
            kind="functional_form", claim="x", subject=(IndicatorId("Y"),), support=0.9,
            scope=Scope((EntityId("USA"),), 1990, 2020),
            provenance=RunProvenance("m", "1", "d", 0),
            detail={"expression": "(A / B)", "searched_alternatives": 4200},
        )
        text = refutation_for(ev)
        assert "(A / B)" in text and "2020" in text and "4,200" in text


class TestEvidenceContract:
    def test_support_is_bounded(self) -> None:
        with pytest.raises(ValueError, match=r"support must be in"):
            Evidence("k", "c", (IndicatorId("A"),), 1.5, Scope((), 2000, 2001),
                     RunProvenance("m", "1", "d", 0))

    def test_claim_must_be_human_readable(self) -> None:
        with pytest.raises(ValueError, match="human-readable"):
            Evidence("k", "  ", (IndicatorId("A"),), 0.5, Scope((), 2000, 2001),
                     RunProvenance("m", "1", "d", 0))


class TestParetoFront:
    def test_keeps_only_undominated_expressions(self) -> None:
        """The goal is the simplest expression that fits well enough, never
        the best-fitting one."""
        from macrodiscovery.modules.symbolic.backends import Expression

        exprs = [
            Expression(Node.var("a"), 0.90, 1, "t"),
            Expression(Node.var("b"), 0.85, 3, "t"),   # dominated
            Expression(Node.binop("+", Node.var("a"), Node.var("b")), 0.95, 3, "t"),
        ]
        front = pareto_front(exprs)
        assert len(front) == 2
        assert front[0].complexity == 1


class TestPromotionGates:
    """A candidate failing most of the gauntlet must not become a hypothesis.

    An earlier version treated only the permutation test as fatal, so a
    candidate that failed out-of-country, out-of-time, benchmark AND bootstrap
    was still promoted. That is precisely the failure this project exists to
    prevent.
    """

    def _record_with(self, outcomes: dict[str, Outcome]):  # type: ignore[no-untyped-def]
        from macrodiscovery.validation.gauntlet import TestResult, ValidationRecord

        ev = Evidence(
            kind="functional_form", claim="Y ~ A", subject=(IndicatorId("Y"),),
            support=0.5, scope=Scope((EntityId("E0"),), 2000, 2020),
            provenance=RunProvenance("m", "1", "d", 0),
            detail={"tree": Node.var("A").to_dict(), "expression": "A"},
        )
        rec = ValidationRecord(candidate=_candidate_from(ev))
        for name, outcome in outcomes.items():
            rec.results[name] = TestResult(name, outcome, 0.5, 0.4, "")
        return rec

    def test_failing_both_holdouts_is_fatal(self) -> None:
        """Holding only where it was fitted describes a sample, not economies."""
        rec = self._record_with({
            "permutation": Outcome.PASSED,
            "out_of_country": Outcome.FAILED,
            "out_of_time": Outcome.FAILED,
            "benchmark": Outcome.PASSED,
        })
        assert rec.fatal_failure is not None
        assert promote(rec.candidate, rec, "cond") is None

    def test_losing_to_a_baseline_is_fatal(self) -> None:
        rec = self._record_with({
            "permutation": Outcome.PASSED, "benchmark": Outcome.FAILED,
        })
        assert rec.fatal_failure is not None
        assert promote(rec.candidate, rec, "cond") is None

    def test_one_holdout_failure_is_informative_not_fatal(self) -> None:
        """Failing out-of-time alone points at a structural break -- that is a
        lead worth following, not a disqualification."""
        rec = self._record_with({
            "permutation": Outcome.PASSED,
            "out_of_country": Outcome.PASSED,
            "out_of_time": Outcome.FAILED,
            "benchmark": Outcome.PASSED,
        })
        assert rec.fatal_failure is None
        assert "structural break" in rec.diagnosis()
        assert promote(rec.candidate, rec, "cond") is not None

    def test_clean_sweep_promotes(self) -> None:
        rec = self._record_with({
            "permutation": Outcome.PASSED, "out_of_country": Outcome.PASSED,
            "out_of_time": Outcome.PASSED, "benchmark": Outcome.PASSED,
        })
        assert rec.fatal_failure is None
        assert promote(rec.candidate, rec, "would fail if X") is not None


class TestCoefficientsSurviveValidation:
    def test_a_scaled_form_is_not_falsely_refuted(self) -> None:
        """Validation must apply the fitted coefficients. Scoring a correct
        structural form against a target on another scale reports a wildly
        negative R2 -- a false refutation, as damaging as a false discovery."""
        rng = np.random.default_rng(30)
        a = rng.uniform(1, 10, 400)
        y = 250.0 * a + 3.0  # same shape, very different scale
        panel = _panel({"Y": y, "A": a}, 20, 20)
        from macrodiscovery.validation.gauntlet import benchmark as bench

        naive = bench(Node.var("A"), panel, "Y", ["A"])
        scaled = bench(Node.var("A"), panel, "Y", ["A"], coefficients=(250.0, 3.0))
        assert naive.metric is not None and scaled.metric is not None
        assert naive.metric < 0 < scaled.metric
        assert scaled.metric > 0.99


class TestGPLearnBackend:
    """The pluggable-backend claim is only real if a second backend works
    without downstream code knowing which one ran."""

    def _backend(self):  # type: ignore[no-untyped-def]
        from macrodiscovery.modules.symbolic.backends import get_backend

        backend = get_backend("gplearn")
        if not backend.available():
            pytest.skip("gplearn not installed")
        return backend

    def test_recovers_a_planted_ratio(self) -> None:

        rng = np.random.default_rng(0)
        a, b = rng.uniform(10, 100, 300), rng.uniform(1, 10, 300)
        front, evaluated = self._backend().search(
            {"A": a, "B": b}, a / b, SearchSpec(max_complexity=10), seed=0
        )
        assert evaluated > 100  # a real search, not an enumeration
        assert max(e.fit for e in front) > 0.99

    def test_is_deterministic(self) -> None:
        """Same slice, context and seed must give the same result, or
        validation cannot tell a real effect from a lucky search."""

        rng = np.random.default_rng(1)
        a, b = rng.uniform(1, 50, 200), rng.uniform(1, 20, 200)
        spec = SearchSpec(max_complexity=8)
        first, _ = self._backend().search({"A": a, "B": b}, a * b, spec, seed=7)
        second, _ = self._backend().search({"A": a, "B": b}, a * b, spec, seed=7)
        assert [str(e.tree) for e in first] == [str(e.tree) for e in second]

    def test_returns_backend_independent_trees(self) -> None:
        """Downstream code must never see a gplearn object -- that is what
        makes 'pluggable' true rather than aspirational."""

        rng = np.random.default_rng(2)
        a = rng.uniform(1, 50, 200)
        front, _ = self._backend().search(
            {"A": a}, a * 3, SearchSpec(max_complexity=6), seed=0
        )
        for expr in front:
            assert isinstance(expr.tree, Node)
            assert expr.tree.variables() <= {"A"}
            expr.tree.evaluate({"A": a})  # our evaluator, not gplearn's

    def test_honours_the_dimensional_filter(self) -> None:
        """A backend that ignored dimensions would let incoherent forms past
        the one filter that runs before fit."""

        rng = np.random.default_rng(3)
        money, ratio = rng.uniform(1, 100, 300), rng.uniform(0, 1, 300)
        spec = SearchSpec(
            max_complexity=8,
            dimensions={"M": Dim.parse("currency"), "R": Dim.parse("ratio")},
            target_dimension=Dim.parse("currency"),
        )
        front, _ = self._backend().search(
            {"M": money, "R": ratio}, money * 2, spec, seed=0
        )
        for expr in front:
            ok, why = is_dimensionally_valid(
                expr.tree, spec.dimensions, spec.target_dimension
            )
            assert ok, f"incoherent form survived: {expr.tree} ({why})"

    def test_reports_a_larger_search_than_enumeration(self) -> None:
        """searched_alternatives sets the permutation bar, so a genetic search
        must report its true scale rather than a token count."""
        from macrodiscovery.modules.symbolic.backends import get_backend

        rng = np.random.default_rng(4)
        a, b = rng.uniform(1, 50, 200), rng.uniform(1, 20, 200)
        spec = SearchSpec(max_complexity=8)
        _, genetic = self._backend().search({"A": a, "B": b}, a / b, spec, seed=0)
        _, enumerated = get_backend("exhaustive").search({"A": a, "B": b}, a / b, spec, seed=0)
        assert genetic > enumerated * 5


class TestAffineFit:
    def test_handles_a_constant_prediction_without_warning(self) -> None:
        """A genetic search produces near-constant programs in quantity; no
        scaling makes a constant explain a varying target."""
        from macrodiscovery.modules.symbolic.backends import _fit_affine

        pred = np.full(100, 3.0)
        y = np.linspace(0, 10, 100)
        fitted, (slope, intercept) = _fit_affine(pred, y)
        assert (slope, intercept) == (1.0, 0.0)
        assert np.allclose(fitted, pred)

    def test_recovers_scale_and_offset(self) -> None:
        rng = np.random.default_rng(5)
        pred = rng.uniform(1, 10, 200)
        _, (slope, intercept) = _fit_affine_check(pred, 250.0 * pred + 3.0)
        assert slope == pytest.approx(250.0, rel=1e-6)
        assert intercept == pytest.approx(3.0, abs=1e-6)


def _fit_affine_check(pred, y):  # type: ignore[no-untyped-def]
    from macrodiscovery.modules.symbolic.backends import _fit_affine

    return _fit_affine(pred, y)
