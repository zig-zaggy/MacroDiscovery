"""Tests for vintage separation and lookahead-bias prevention.

The `as_of` machinery is what makes a predictive model honest. Its failure mode
is silent: a panel built without it contains information that did not exist at
the time being modelled, the backtest scores well, and nothing errors. These
tests are the only thing standing between that and a flattering, wrong result.
"""

from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path

import pytest

from macrodiscovery.graph.store import ObservationStore
from macrodiscovery.types import (
    EntityId,
    Frequency,
    IndicatorId,
    Observation,
    Period,
    Provenance,
    SourceId,
    Unit,
)

PROV = Provenance(
    source=SourceId("test"),
    source_series="X",
    retrieved_at=datetime(2026, 1, 1, tzinfo=UTC),
    request_fingerprint="abc",
    raw_cache_ref="test/abc",
)


def _obs(year: int, value: float, released: date | None) -> Observation:
    return Observation(
        entity=EntityId("USA"),
        indicator=IndicatorId("GDP"),
        period=Period.annual(year),
        value=value,
        unit=Unit("currency", "USD"),
        provenance=PROV,
        released_at=released,
    )


class TestKnowableAt:
    def test_released_before_is_knowable(self) -> None:
        o = _obs(2020, 1.0, date(2021, 4, 30))
        assert o.knowable_at(date(2021, 5, 1))
        assert o.knowable_at(date(2021, 4, 30))  # same day counts

    def test_released_after_is_not_knowable(self) -> None:
        """The Q1-GDP-published-in-April case: a March forecast must not see it."""
        o = _obs(2020, 1.0, date(2021, 4, 30))
        assert not o.knowable_at(date(2021, 3, 1))

    def test_unknown_release_fails_closed(self) -> None:
        """An observation with no release date is treated as NOT knowable.

        Assuming availability is precisely the optimistic error that produces
        flattering backtests, so the default must be the pessimistic one.
        """
        o = _obs(2020, 1.0, None)
        assert not o.knowable_at(date(2030, 1, 1))


class TestAsOfPanel:
    @pytest.fixture
    def store(self, tmp_path: Path) -> ObservationStore:
        s = ObservationStore(tmp_path / "store")
        s.write(
            [
                _obs(2018, 100.0, date(2019, 4, 1)),
                _obs(2019, 110.0, date(2020, 4, 1)),
                _obs(2020, 120.0, date(2021, 4, 1)),
                _obs(2021, 130.0, date(2022, 4, 1)),
            ]
        )
        return s

    def test_excludes_unreleased_observations(self, store: ObservationStore) -> None:
        panel = store.as_of_panel(["GDP"], as_of=date(2020, 6, 1))
        years = sorted(panel.frame.index.get_level_values("year"))
        assert years == [2018, 2019]  # 2020 and 2021 not yet published

    def test_full_panel_sees_everything(self, store: ObservationStore) -> None:
        panel = store.panel(["GDP"])
        assert len(panel.frame) == 4

    def test_reports_what_it_excluded(self, store: ObservationStore) -> None:
        """A silent exclusion would make the panel look complete when it is not."""
        panel = store.as_of_panel(["GDP"], as_of=date(2020, 6, 1))
        assert panel.dropped["excluded_unreleased_at_as_of"] == 2

    def test_observations_without_release_are_excluded(self, tmp_path: Path) -> None:
        s = ObservationStore(tmp_path / "store")
        s.write([_obs(2018, 100.0, date(2019, 4, 1)), _obs(2019, 110.0, None)])
        panel = s.as_of_panel(["GDP"], as_of=date(2030, 1, 1))
        assert sorted(panel.frame.index.get_level_values("year")) == [2018]

    def test_as_of_before_any_release_is_empty(self, store: ObservationStore) -> None:
        panel = store.as_of_panel(["GDP"], as_of=date(2000, 1, 1))
        assert panel.frame.empty


class TestReleasedAtRoundtrip:
    def test_survives_storage(self, tmp_path: Path) -> None:
        store = ObservationStore(tmp_path / "store")
        original = _obs(2020, 1.0, date(2021, 4, 30))
        store.write([original])
        restored = store.observations()[0]
        assert restored.released_at == date(2021, 4, 30)
        assert restored == original

    def test_none_survives_storage(self, tmp_path: Path) -> None:
        store = ObservationStore(tmp_path / "store")
        store.write([_obs(2020, 1.0, None)])
        assert store.observations()[0].released_at is None


class TestHighFrequencyPeriods:
    """Daily and weekly periods, for market data (OHLCVT)."""

    def test_daily_period_roundtrips_through_date(self) -> None:
        d = date(2024, 3, 15)
        p = Period.daily(d)
        assert p.frequency is Frequency.DAILY
        assert p.to_date() == d
        assert str(p) == "2024-03-15"

    def test_daily_handles_leap_year(self) -> None:
        d = date(2024, 12, 31)  # day 366 of a leap year
        assert Period.daily(d).to_date() == d

    def test_quarterly_from_date(self) -> None:
        assert Period.from_date(date(2024, 5, 12), Frequency.QUARTERLY).subperiod == 2

    def test_monthly_from_date(self) -> None:
        assert Period.from_date(date(2024, 5, 12), Frequency.MONTHLY).subperiod == 5

    def test_daily_subperiod_bounds_enforced(self) -> None:
        with pytest.raises(ValueError, match="out of range"):
            Period(2024, Frequency.DAILY, 367)

    def test_period_ordering_via_date(self) -> None:
        assert Period.daily(date(2024, 1, 1)).to_date() < Period.daily(date(2024, 6, 1)).to_date()
        assert Period.annual(2020).to_date() < Period.annual(2021).to_date()


class TestVintageSelection:
    """With a revision history, as_of must return the LATEST value published by
    that date -- not an arbitrary surviving one."""

    @pytest.fixture
    def revised(self, tmp_path: Path) -> ObservationStore:
        s = ObservationStore(tmp_path / "store")
        # One period, three published values -- the real Q1-2024 GDP pattern.
        s.write(
            [
                _obs(2024, 22768.9, date(2024, 4, 25)),
                _obs(2024, 22749.8, date(2024, 5, 30)),
                _obs(2024, 22758.8, date(2024, 6, 27)),
            ]
        )
        return s

    def test_returns_latest_published_by_as_of(self, revised: ObservationStore) -> None:
        got = {
            d: revised.as_of_panel(["GDP"], as_of=d).frame.iloc[0, 0]
            for d in (date(2024, 5, 1), date(2024, 6, 15), date(2025, 1, 1))
        }
        assert got[date(2024, 5, 1)] == 22768.9   # only the April print exists
        assert got[date(2024, 6, 15)] == 22749.8  # May revision supersedes it
        assert got[date(2025, 1, 1)] == 22758.8   # June revision is final

    def test_reports_superseded_count(self, revised: ObservationStore) -> None:
        panel = revised.as_of_panel(["GDP"], as_of=date(2025, 1, 1))
        assert panel.dropped["superseded_revisions"] == 2

    def test_one_row_per_period_despite_revisions(self, revised: ObservationStore) -> None:
        panel = revised.as_of_panel(["GDP"], as_of=date(2025, 1, 1))
        assert len(panel.frame) == 1
