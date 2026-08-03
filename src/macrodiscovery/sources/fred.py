"""FRED / ALFRED connector.

FRED is depth where WDI is breadth: ~800k series covering US monetary, fiscal,
financial, and real-economy variables at daily through annual frequency.

Its distinguishing feature is **ALFRED vintages** -- data as it was published on
a given date. Every other source in this project publishes one current value
per period, so `released_at` is at best a coarse upper bound. FRED gives the
real thing: each observation carries the interval during which it was the
published figure, so a model can be fed exactly what a forecaster would have
seen. Q1 2024 real GDP was 22,768.9 on 25 April, revised to 22,749.8 on 30 May,
then 22,758.8 on 27 June -- and a backtest that uses the final figure to
"predict" May is not a backtest.

Requires a free API key: https://fredaccount.stlouisfed.org/apikeys
Set FRED_API_KEY in the environment or a .env file; never commit it.

Licensing: FRED aggregates series whose terms vary by originating provider, so
it is UNREVIEWED in the licence gate -- cacheable and analysable locally, but
not redistributable without a per-series review. See ADR-0008.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from datetime import date
from typing import Any

from ..types import Frequency, Layer, SourceId
from .base import DataSource, SeriesDescriptor
from .cache import CachedResponse

FRED = SourceId("fred")

# Frequency codes FRED reports, mapped to ours.
_FREQ = {
    "D": Frequency.DAILY,
    "W": Frequency.WEEKLY,
    "BW": Frequency.WEEKLY,
    "M": Frequency.MONTHLY,
    "Q": Frequency.QUARTERLY,
    "SA": Frequency.QUARTERLY,
    "A": Frequency.ANNUAL,
}


class MissingAPIKey(RuntimeError):
    """FRED requires a key; absence is reported rather than guessed around."""


@dataclass(frozen=True, slots=True)
class FredRecord:
    """One raw FRED observation, before harmonization.

    `realtime_start` is when this value became the published figure. That is
    the field the whole vintage design exists to capture.
    """

    series_id: str
    date: str
    value: float | None
    realtime_start: str
    realtime_end: str
    units: str
    frequency: str
    seasonal_adjustment: str
    title: str


@dataclass(frozen=True, slots=True)
class FredSeriesMeta:
    series_id: str
    title: str
    units: str
    units_short: str
    frequency: str
    frequency_short: str
    seasonal_adjustment: str
    observation_start: str
    observation_end: str
    last_updated: str
    popularity: int
    notes: str = ""


def load_api_key(explicit: str | None = None) -> str:
    """Find the API key, or explain how to supply one.

    Checked in order: the argument, FRED_API_KEY, then a .env file. The .env
    path exists so a key never has to be pasted into a shell history or a
    source file.
    """
    if explicit:
        return explicit
    key = os.environ.get("FRED_API_KEY")
    if key:
        return key.strip()
    for candidate in (".env", "data/.env"):
        try:
            with open(candidate, encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if line.startswith("FRED_API_KEY"):
                        _, _, value = line.partition("=")
                        if value.strip():
                            return value.strip().strip("'\"")
        except OSError:
            continue
    raise MissingAPIKey(
        "FRED requires an API key. Get a free one at "
        "https://fredaccount.stlouisfed.org/apikeys, then either set "
        "FRED_API_KEY in the environment or add a line "
        "'FRED_API_KEY=...' to a .env file (which is gitignored)."
    )


class FredSource(DataSource):
    id = FRED
    base_url = "https://api.stlouisfed.org/fred"
    rate_limit_seconds = 0.6  # FRED allows 120 requests/minute.
    layers = frozenset(
        {
            Layer.MONETARY,
            Layer.FINANCIAL,
            Layer.PRODUCTION,
            Layer.COMPOSITION,
            Layer.PHYSICAL,
        }
    )

    def __init__(self, cache: Any, *, offline: bool = False, api_key: str | None = None) -> None:
        super().__init__(cache, offline=offline)
        # In offline mode the key is unnecessary: everything comes from cache.
        try:
            self._api_key: str | None = load_api_key(api_key)
        except MissingAPIKey:
            if not offline:
                raise
            self._api_key = None

    def _build_url(self, endpoint: str, params: dict[str, Any]) -> str:
        from urllib.parse import urlencode

        full = {**params, "api_key": self._api_key, "file_type": "json"}
        query = urlencode({k: v for k, v in full.items() if v is not None})
        return f"{self.base_url}/{endpoint}?{query}"

    def _cache_params(self, params: dict[str, Any]) -> dict[str, Any]:
        """Cache-key params with the secret removed.

        The key must never reach the cache metadata on disk, and it is not part
        of a request's identity anyway -- the same query with a different key
        returns the same data.
        """
        return {k: v for k, v in params.items() if k != "api_key"}

    def series_meta(self, series_id: str, *, refresh: bool = False) -> FredSeriesMeta | None:
        resp = self.fetch("series", {"series_id": series_id}, refresh=refresh)
        payload = resp.json()
        rows = payload.get("seriess") or []
        if not rows:
            return None
        s = rows[0]
        return FredSeriesMeta(
            series_id=s["id"],
            title=s.get("title", ""),
            units=s.get("units", ""),
            units_short=s.get("units_short", ""),
            frequency=s.get("frequency", ""),
            frequency_short=s.get("frequency_short", ""),
            seasonal_adjustment=s.get("seasonal_adjustment_short", ""),
            observation_start=s.get("observation_start", ""),
            observation_end=s.get("observation_end", ""),
            last_updated=s.get("last_updated", ""),
            popularity=int(s.get("popularity", 0) or 0),
            notes=(s.get("notes") or "")[:2000],
        )

    def catalog(self, *, refresh: bool = False) -> Iterable[SeriesDescriptor]:
        """FRED has ~800k series; a full catalog sweep is neither possible nor
        wanted. Callers name the series they need."""
        return []

    def observations(
        self,
        series_id: str,
        *,
        start: str | None = None,
        end: str | None = None,
        all_vintages: bool = True,
        refresh: bool = False,
    ) -> Iterator[tuple[FredRecord, CachedResponse]]:
        """Observations for one series.

        With `all_vintages` (the default), every revision is returned, each
        tagged with the interval during which it was the published value. That
        is what makes genuine point-in-time reconstruction possible, and it is
        the reason this connector exists.

        Without it, only the current figure is returned -- smaller, and enough
        for descriptive work where revisions do not matter.
        """
        meta = self.series_meta(series_id, refresh=refresh)
        params: dict[str, Any] = {
            "series_id": series_id,
            "observation_start": start or "1776-07-04",
            "observation_end": end or "9999-12-31",
        }
        if all_vintages:
            # The full real-time window: every vintage FRED holds.
            params["realtime_start"] = "1776-07-04"
            params["realtime_end"] = "9999-12-31"

        # FRED paginates at 100,000 rows and does NOT error when a series
        # exceeds it -- it silently returns the first page. NFCI has 909,772
        # vintage-observations; storing 100,000 of them and calling it complete
        # is exactly the quiet data loss this project cannot afford.
        params["limit"] = 100000
        offset = 0
        while True:
            page_params = {**params, "offset": offset}
            try:
                resp = self.fetch("series/observations", page_params, refresh=refresh)
            except Exception:
                if not all_vintages or offset > 0:
                    raise
                # FRED caps a request at 2,000 vintage dates. Daily series blow
                # through that (DGS10 has 5,078) -- but daily market data is not
                # revised, so its "vintages" are just publication dates and the
                # current values are the point-in-time values. Fall back rather
                # than lose the series.
                params.pop("realtime_start", None)
                params.pop("realtime_end", None)
                page_params = {**params, "offset": offset}
                resp = self.fetch("series/observations", page_params, refresh=refresh)

            payload = resp.json()
            rows = payload.get("observations", [])
            for row in rows:
                raw = row.get("value")
                # FRED writes "." for a missing observation (a market holiday, a
                # discontinued month). That is an absent measurement, not a zero.
                value = None
                if raw not in (None, ".", ""):
                    try:
                        value = float(raw)
                    except ValueError:
                        value = None
                yield (
                    FredRecord(
                        series_id=series_id,
                        date=row["date"],
                        value=value,
                        realtime_start=row.get("realtime_start", ""),
                        realtime_end=row.get("realtime_end", ""),
                        units=meta.units if meta else "",
                        frequency=meta.frequency_short if meta else "",
                        seasonal_adjustment=meta.seasonal_adjustment if meta else "",
                        title=meta.title if meta else "",
                    ),
                    resp,
                )

            total = int(payload.get("count", 0) or 0)
            offset += len(rows)
            if not rows or offset >= total:
                return

    def frequency_of(self, meta: FredSeriesMeta | None) -> Frequency:
        if meta is None:
            return Frequency.ANNUAL
        return _FREQ.get(meta.frequency_short.strip().upper(), Frequency.ANNUAL)


def parse_fred_date(text: str) -> date | None:
    try:
        return date.fromisoformat(text)
    except (ValueError, TypeError):
        return None
