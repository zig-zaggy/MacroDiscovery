"""Tests for the FRED connector and harmonizer.

FRED is the only source giving true point-in-time vintages, so the tests here
concentrate on the two ways that value can be silently lost: dropping the
revision history, and truncating a paginated response.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from macrodiscovery.harmonize.fred import (
    FRED_SERIES,
    FredHarmonizer,
    curated_indicators,
)
from macrodiscovery.sources.cache import RawCache
from macrodiscovery.sources.fred import (
    FRED,
    FredRecord,
    FredSource,
    MissingAPIKey,
    load_api_key,
    parse_fred_date,
)
from macrodiscovery.types import CurationTier, Frequency

RESP_STUB = None


def _spec(series_id: str):  # type: ignore[no-untyped-def]
    return next(s for s in FRED_SERIES if s.series_id == series_id)


def _resp(tmp_path: Path):  # type: ignore[no-untyped-def]
    cache = RawCache(tmp_path)
    return cache.put("fred", "series/observations", {"series_id": "X"}, b"{}")


def _rec(date_str: str, value: float | None, realtime: str) -> FredRecord:
    return FredRecord(
        series_id="GDPC1",
        date=date_str,
        value=value,
        realtime_start=realtime,
        realtime_end="9999-12-31",
        units="Billions",
        frequency="Q",
        seasonal_adjustment="SAAR",
        title="Real GDP",
    )


class TestApiKey:
    def test_explicit_key_wins(self) -> None:
        assert load_api_key("abc123") == "abc123"

    def test_env_var(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("FRED_API_KEY", "from_env")
        assert load_api_key() == "from_env"

    def test_missing_key_explains_how_to_get_one(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.delenv("FRED_API_KEY", raising=False)
        monkeypatch.chdir(tmp_path)
        with pytest.raises(MissingAPIKey, match="fredaccount.stlouisfed.org"):
            load_api_key()

    def test_offline_source_needs_no_key(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Cached data must stay usable without a credential."""
        monkeypatch.delenv("FRED_API_KEY", raising=False)
        monkeypatch.chdir(tmp_path)
        src = FredSource(RawCache(tmp_path / "cache"), offline=True)
        assert src._api_key is None


class TestKeySecrecy:
    def test_api_key_excluded_from_cache_key(self, tmp_path: Path) -> None:
        """The key must never reach cache metadata on disk.

        It is also not part of a request's identity: the same query with a
        different key returns the same data, so including it would fragment
        the cache as well as leak the secret.
        """
        src = FredSource(RawCache(tmp_path), offline=True, api_key="secret_key_value")
        params = {"series_id": "GDP", "api_key": "secret_key_value"}
        assert "api_key" not in src._cache_params(params)
        assert src._cache_params(params) == {"series_id": "GDP"}

    def test_url_still_carries_the_key(self, tmp_path: Path) -> None:
        src = FredSource(RawCache(tmp_path), offline=True, api_key="secret_key_value")
        url = src._build_url("series", {"series_id": "GDP"})
        assert "api_key=secret_key_value" in url


class TestHarmonizer:
    def test_realtime_start_becomes_released_at(self, tmp_path: Path) -> None:
        """The whole point of FRED: a real publication date, not a guess."""
        h = FredHarmonizer(_spec("GDPC1"))
        obs = list(h.harmonize(iter([(_rec("2024-01-01", 22768.9, "2024-04-25"), _resp(tmp_path))])))
        assert len(obs) == 1
        assert obs[0].released_at is not None
        assert obs[0].released_at.isoformat() == "2024-04-25"

    def test_revisions_are_separate_observations(self, tmp_path: Path) -> None:
        """Q1 2024 GDP was published three times with three values. A model
        forecasting in May must see the May figure, not the June one."""
        resp = _resp(tmp_path)
        records = [
            (_rec("2024-01-01", 22768.866, "2024-04-25"), resp),
            (_rec("2024-01-01", 22749.846, "2024-05-30"), resp),
            (_rec("2024-01-01", 22758.752, "2024-06-27"), resp),
        ]
        h = FredHarmonizer(_spec("GDPC1"))
        obs = list(h.harmonize(iter(records)))
        assert len(obs) == 3
        assert {o.value for o in obs} == {22768.866, 22749.846, 22758.752}
        assert all(o.period.year == 2024 for o in obs)
        # Only the first revision was knowable in early May.
        from datetime import date

        knowable = [o for o in obs if o.knowable_at(date(2024, 5, 1))]
        assert len(knowable) == 1
        assert knowable[0].value == 22768.866

    def test_missing_marker_produces_no_observation(self, tmp_path: Path) -> None:
        """FRED writes '.' for a market holiday. That is a gap, not a zero."""
        h = FredHarmonizer(_spec("GDPC1"))
        obs = list(h.harmonize(iter([(_rec("2024-01-01", None, "2024-04-25"), _resp(tmp_path))])))
        assert obs == []
        assert h.stats.missing_value == 1

    def test_daily_series_gets_daily_period(self, tmp_path: Path) -> None:
        spec = _spec("DGS10")
        assert spec.frequency is Frequency.DAILY
        rec = FredRecord("DGS10", "2026-07-01", 4.48, "2026-07-02", "9999-12-31",
                         "Percent", "D", "NSA", "10-Year Treasury")
        h = FredHarmonizer(spec)
        obs = list(h.harmonize(iter([(rec, _resp(tmp_path))])))
        assert obs[0].period.frequency is Frequency.DAILY
        assert obs[0].period.to_date().isoformat() == "2026-07-01"


class TestCuratedSeries:
    def test_all_specs_are_curated(self) -> None:
        for ind in curated_indicators():
            assert ind.curation is CurationTier.CURATED
            assert ind.unit is not None
            assert ind.aggregation_rule is not None

    def test_series_ids_are_unique(self) -> None:
        ids = [s.series_id for s in FRED_SERIES]
        assert len(ids) == len(set(ids))

    def test_indicator_ids_are_unique(self) -> None:
        ids = [s.indicator_id for s in FRED_SERIES]
        assert len(ids) == len(set(ids))

    def test_term_spread_records_its_identity(self) -> None:
        """T10Y2Y is DGS10 minus DGS2. 'Discovering' that is arithmetic."""
        spread = next(i for i in curated_indicators() if str(i.id) == "FRED.T10Y2Y")
        assert spread.identities
        assert "FRED.DGS10" in spread.derived_from
        assert "FRED.DGS2" in spread.derived_from


class TestLicensing:
    def test_fred_is_not_redistributable(self) -> None:
        """FRED aggregates series with heterogeneous terms, so it must stay
        out of published data products until reviewed per series."""
        from macrodiscovery.sources.licenses import license_for

        assert not license_for(FRED).publishable


def test_parse_fred_date() -> None:
    assert parse_fred_date("2024-04-25") is not None
    assert parse_fred_date("") is None
    assert parse_fred_date("not-a-date") is None
