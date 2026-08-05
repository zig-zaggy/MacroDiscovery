"""Tests for the graph/search-space expansion: memberships, concepts,
alternative-source, spatial lags, structural breaks, per-bloc fits, lags.

The planted-data style follows test_phase2: synthetic panels where the right
answer is known by construction, so a regression is a wrong answer rather
than a changed number.
"""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest

from macrodiscovery.modules.base import RunContext, Transform
from macrodiscovery.modules.breaks import BreaksConfig, StructuralBreaks
from macrodiscovery.modules.symbolic.blocs import fit_per_bloc, heterogeneity_evidence
from macrodiscovery.modules.symbolic.engine import base_name, build_frame, lag_of
from macrodiscovery.modules.symbolic.expression import Node
from macrodiscovery.registry.concepts import alternatives_for, swap_map
from macrodiscovery.registry.memberships import MEMBERSHIPS, membership_relations
from macrodiscovery.validation.gauntlet import Outcome, alternative_source


def _panel(data: dict[str, np.ndarray], n_ent: int, n_yr: int) -> pd.DataFrame:
    idx = pd.MultiIndex.from_product(
        [[f"E{i:02d}" for i in range(n_ent)], range(2000, 2000 + n_yr)],
        names=["entity", "year"],
    )
    return pd.DataFrame(data, index=idx)


class TestMemberships:
    def test_brexit_ends_gbr_membership_at_2019(self) -> None:
        years = {
            r.period.year for r in membership_relations()
            if r.source == "GBR" and r.target == "EUU"
        }
        assert max(years) == 2019
        assert 1973 in years

    def test_indonesia_opec_re_entry_is_one_year(self) -> None:
        years = sorted(
            r.period.year for r in membership_relations()
            if r.source == "IDN" and r.target == "OPC"
        )
        assert 2016 in years
        assert 2009 not in years and 2015 not in years

    def test_open_memberships_stop_at_the_horizon(self) -> None:
        years = {
            r.period.year for r in membership_relations(horizon=2024)
            if r.source == "FRA" and r.target == "EUU"
        }
        assert max(years) == 2024

    def test_intervals_are_well_formed(self) -> None:
        for member, org, start, end in MEMBERSHIPS:
            assert len(member) == 3 and len(org) == 3
            if end is not None:
                assert end >= start


class TestConcepts:
    def test_alternatives_cross_sources_only(self) -> None:
        alts = alternatives_for("NY.GDP.MKTP.CD")
        assert all(a.startswith("PWT.") for a in alts)
        # The same-source constant-dollar variant is NOT an alternative:
        # swapping within a source tests the deflator, not the measurement.
        assert "NY.GDP.MKTP.KD" not in alts

    def test_swap_map_only_covers_mapped_concepts(self) -> None:
        swaps = swap_map(("EN.GHG.CO2.PC.CE.AR5", "UNMAPPED.THING"))
        assert swaps == {"EN.GHG.CO2.PC.CE.AR5": "OWID.CO2.PER_CAPITA"}


class TestAlternativeSource:
    def test_survives_an_agreeing_measurement(self) -> None:
        rng = np.random.default_rng(40)
        a = rng.uniform(1, 10, size=600)
        y = 3 * a + rng.normal(scale=0.2, size=600)
        # The alternative measures the same thing on another scale, with its
        # own small measurement error.
        a_alt = 1.6 * a + rng.normal(scale=0.2, size=600)
        panel = _panel({"Y": y, "A": a, "A2": a_alt}, 30, 20)
        r = alternative_source(Node.var("A"), panel, "Y", ["A"], swaps={"A": "A2"})
        assert r.outcome is Outcome.PASSED

    def test_fails_when_the_alternative_disagrees(self) -> None:
        rng = np.random.default_rng(41)
        a = rng.uniform(1, 10, size=600)
        y = 3 * a + rng.normal(scale=0.2, size=600)
        noise = rng.uniform(1, 10, size=600)  # "alternative" unrelated to A
        panel = _panel({"Y": y, "A": a, "A2": noise}, 30, 20)
        r = alternative_source(Node.var("A"), panel, "Y", ["A"], swaps={"A": "A2"})
        assert r.outcome is Outcome.FAILED

    def test_no_applicable_swap_is_inconclusive_not_passed(self) -> None:
        rng = np.random.default_rng(42)
        panel = _panel({"Y": rng.normal(size=100), "A": rng.normal(size=100)}, 5, 20)
        r = alternative_source(Node.var("A"), panel, "Y", ["A"], swaps={"A": "MISSING"})
        assert r.outcome is Outcome.INCONCLUSIVE


class TestStructuralBreaks:
    def _slice(self, panel: pd.DataFrame):  # type: ignore[no-untyped-def]
        from macrodiscovery.modules.base import GraphSlice, Scope
        from macrodiscovery.types import EntityId

        years = panel.index.get_level_values("year")
        return GraphSlice(
            panel=panel, indicators={}, dataset_version="test",
            scope=Scope(
                entities=tuple(EntityId(e) for e in
                               sorted(set(panel.index.get_level_values("entity")))),
                year_min=int(years.min()), year_max=int(years.max()),
            ),
        )

    def test_finds_a_planted_step(self) -> None:
        rng = np.random.default_rng(50)
        cols = []
        for _ in range(12):
            s = rng.normal(0, 0.5, size=30)
            s[15:] += 4.0  # Step at year 2015
            cols.append(s)
        panel = _panel({"X": np.concatenate(cols)}, 12, 30)
        module = StructuralBreaks(BreaksConfig(min_years=12))
        result = module.run(self._slice(panel), RunContext(seed=0))
        planted = [
            b for ev in result.evidence if ev.kind == "structural_break"
            for b in ev.detail["breaks"]
        ]
        assert planted, "no break found where one was planted"
        assert all(abs(b["year"] - 2015) <= 1 for b in planted)

    def test_reports_synchronised_breaks_as_a_common_shock(self) -> None:
        rng = np.random.default_rng(51)
        cols = []
        for _ in range(15):
            s = rng.normal(0, 0.5, size=30)
            s[15:] += 4.0
            cols.append(s)
        panel = _panel({"X": np.concatenate(cols)}, 15, 30)
        module = StructuralBreaks(BreaksConfig(min_years=12))
        result = module.run(self._slice(panel), RunContext(seed=0))
        shocks = [e for e in result.evidence if e.kind == "common_shock"]
        assert shocks and any(
            y in {2014, 2015, 2016} for y, _ in shocks[0].detail["years"]
        )

    def test_white_noise_yields_no_breaks(self) -> None:
        rng = np.random.default_rng(52)
        panel = _panel({"X": rng.normal(size=12 * 30)}, 12, 30)
        module = StructuralBreaks(BreaksConfig(min_years=12))
        result = module.run(self._slice(panel), RunContext(seed=0))
        assert not [e for e in result.evidence if e.kind == "structural_break"]


class TestPerBlocFits:
    def test_recovers_planted_bloc_slopes(self) -> None:
        rng = np.random.default_rng(60)
        rows, idx = [], []
        for i in range(40):
            slope = 5.0 if i < 20 else 1.0
            for yr in range(2000, 2020):
                a = rng.uniform(1, 10)
                rows.append({"Y": slope * a + rng.normal(scale=0.1), "A": a})
                idx.append((f"E{i:02d}", yr))
        panel = pd.DataFrame(
            rows, index=pd.MultiIndex.from_tuples(idx, names=["entity", "year"])
        )
        blocs = {
            "steep": [f"E{i:02d}" for i in range(20)],
            "shallow": [f"E{i:02d}" for i in range(20, 40)],
        }
        fits = {f.bloc: f for f in fit_per_bloc(Node.var("A"), panel, "Y", blocs)}
        assert abs(fits["steep"].slope - 5.0) < 0.1
        assert abs(fits["shallow"].slope - 1.0) < 0.1

    def test_slope_divergence_is_reported_as_heterogeneity(self) -> None:
        from macrodiscovery.modules.base import GraphSlice, Scope
        from macrodiscovery.modules.symbolic.blocs import BlocFit
        from macrodiscovery.types import EntityId

        sl = GraphSlice(
            panel=_panel({"Y": np.zeros(40), "A": np.zeros(40)}, 2, 20),
            indicators={}, dataset_version="test",
            scope=Scope((EntityId("AAA"),), 2000, 2020),
        )
        fits = [
            BlocFit("fast", 20, 400, 0.9, 5.0, 0.0),
            BlocFit("slow", 20, 400, 0.9, 1.0, 0.0),
        ]
        evs = heterogeneity_evidence(
            Node.var("A"), "Y", fits, sl, RunContext(seed=0), bloc_kind="test"
        )
        assert len(evs) == 1
        assert evs[0].kind == "bloc_heterogeneity"
        assert "different strengths" in evs[0].claim


class TestLagsAndPerVariableTransforms:
    def test_lag_columns_shift_within_entity(self) -> None:
        panel = _panel({"X": np.arange(40, dtype=float)}, 2, 20)
        frame = build_frame(panel, "X", [], Transform.LEVELS, {}, {"X": (1,)})
        # First year of each entity has no lag; second year's lag is the first
        # year's value.
        e0 = frame.xs("E00", level="entity")
        e1 = frame.xs("E01", level="entity")
        assert np.isnan(e0["X.L1"].iloc[0]) and np.isnan(e1["X.L1"].iloc[0])
        assert e0["X.L1"].iloc[1] == e0["X"].iloc[0]
        # The lag never crosses the entity boundary.
        assert e1["X.L1"].iloc[1] == e1["X"].iloc[0] != e0["X"].iloc[-1]

    def test_base_name_and_lag_parse_round_trip(self) -> None:
        assert base_name("NY.GDP.PCAP.CD.L2") == "NY.GDP.PCAP.CD"
        assert lag_of("NY.GDP.PCAP.CD.L2") == 2
        assert base_name("NY.GDP.PCAP.CD") == "NY.GDP.PCAP.CD"
        assert lag_of("NY.GDP.PCAP.CD") == 0

    def test_per_variable_transform_applies_to_that_variable_only(self) -> None:
        panel = _panel(
            {"Y": np.linspace(1, 40, 40), "X": np.linspace(1, 40, 40)}, 2, 20
        )
        frame = build_frame(
            panel, "Y", ["X"], Transform.LEVELS, {"X": Transform.LOG}, {}
        )
        assert np.allclose(frame["Y"], panel["Y"])
        assert np.allclose(frame["X"].to_numpy(),
                           np.log(panel["X"].to_numpy()))


class TestBilateralGuards:
    def test_aggregates_never_become_remittance_edges(self) -> None:
        from macrodiscovery.harmonize.bilateral import RemittancesHarmonizer
        from macrodiscovery.registry.entities import EntityRegistry
        from macrodiscovery.sources.cache import CachedResponse
        from macrodiscovery.types import Entity, EntityId, EntityKind

        reg = EntityRegistry([
            Entity(EntityId("USA"), "United States", EntityKind.COUNTRY),
            Entity(EntityId("MEX"), "Mexico", EntityKind.COUNTRY),
            Entity(EntityId("WLD"), "World", EntityKind.AGGREGATE),
        ])
        resp = CachedResponse(
            fingerprint="f", source="knomad_remittances",
            endpoint="data360/data", params={}, body=b"{}",
            retrieved_at=datetime(2026, 1, 1, tzinfo=UTC),
        )
        rows = [
            ({"REF_AREA": "USA", "COMP_BREAKDOWN_1": "WB_KNOMAD_MEX",
              "OBS_VALUE": "52595.3", "TIME_PERIOD": "2021"}, resp),
            ({"REF_AREA": "USA", "COMP_BREAKDOWN_1": "WB_KNOMAD_WLD",
              "OBS_VALUE": "200216.1", "TIME_PERIOD": "2021"}, resp),
            ({"REF_AREA": "WLD", "COMP_BREAKDOWN_1": "WB_KNOMAD_MEX",
              "OBS_VALUE": "54130.1", "TIME_PERIOD": "2021"}, resp),
        ]
        h = RemittancesHarmonizer(reg)
        rels = h.harmonize(iter(rows))
        assert len(rels) == 1
        assert (str(rels[0].source), str(rels[0].target)) == ("USA", "MEX")
        assert h.stats.unresolved == 2
