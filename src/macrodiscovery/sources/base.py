"""The connector contract.

Connectors fetch and cache verbatim. They never clean, never interpolate, never
unit-convert -- all transformation happens in the harmonizer, where it is
recorded in provenance. A connector that quietly fixes a unit makes that change
invisible and unreproducible.

See `docs/specs/data-sources.md` section 1.
"""

from __future__ import annotations

import time
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import Any

from ..types import Layer, SourceId
from .cache import CachedResponse, RawCache, fingerprint


@dataclass(frozen=True, slots=True)
class SeriesDescriptor:
    """One series a source offers, with its native metadata.

    `catalog()` returns these so ingestion can sweep broadly rather than
    requiring every series to be named in advance.
    """

    native_id: str
    name: str
    source: SourceId
    unit_hint: str = ""
    description: str = ""
    extra: dict[str, Any] | None = None


class FetchError(RuntimeError):
    """A source request failed after retries."""


class DataSource(ABC):
    """Base connector. Handles caching, retry, and rate limiting.

    With a dozen-plus sources planned, shared behaviour here earns its keep
    quickly; subclasses implement only their API's specifics.
    """

    id: SourceId
    layers: frozenset[Layer]
    base_url: str
    rate_limit_seconds: float = 0.0

    def __init__(self, cache: RawCache, *, offline: bool = False) -> None:
        self.cache = cache
        self.offline = offline
        self._last_request: float = 0.0

    @abstractmethod
    def catalog(self) -> Iterable[SeriesDescriptor]:
        """Series this source offers."""

    def _throttle(self) -> None:
        if self.rate_limit_seconds:
            elapsed = time.monotonic() - self._last_request
            if elapsed < self.rate_limit_seconds:
                time.sleep(self.rate_limit_seconds - elapsed)
        self._last_request = time.monotonic()

    def fetch(
        self,
        endpoint: str,
        params: dict[str, Any],
        *,
        refresh: bool = False,
        retries: int = 3,
    ) -> CachedResponse:
        """Fetch a URL, serving from cache when possible.

        Cache-first is the default: it makes repeat runs offline-capable and
        keeps us from re-requesting data a source has already given us.
        """
        fp = fingerprint(str(self.id), endpoint, params)
        if not refresh:
            hit = self.cache.get(str(self.id), fp)
            if hit is not None:
                return hit

        if self.offline:
            raise FetchError(
                f"{self.id}: {endpoint} not in cache and connector is offline "
                f"(fingerprint {fp[:12]})"
            )

        url = self._build_url(endpoint, params)
        last_error: Exception | None = None
        for attempt in range(retries):
            try:
                self._throttle()
                with urllib.request.urlopen(url, timeout=60) as resp:
                    body = resp.read()
                return self.cache.put(str(self.id), endpoint, params, body)
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                last_error = exc
                if attempt < retries - 1:
                    time.sleep(2**attempt)
        raise FetchError(f"{self.id}: {url} failed after {retries} attempts: {last_error}")

    def _build_url(self, endpoint: str, params: dict[str, Any]) -> str:
        from urllib.parse import urlencode

        sep = "" if endpoint.startswith("/") or self.base_url.endswith("/") else "/"
        query = urlencode({k: v for k, v in params.items() if v is not None})
        return f"{self.base_url}{sep}{endpoint}?{query}"

    def fetch_paginated(
        self,
        endpoint: str,
        params: dict[str, Any],
        *,
        page_param: str = "page",
        refresh: bool = False,
    ) -> Iterator[CachedResponse]:
        """Walk a paginated endpoint. Subclasses supply `total_pages`."""
        page = 1
        while True:
            page_params = {**params, page_param: page}
            resp = self.fetch(endpoint, page_params, refresh=refresh)
            yield resp
            total = self.total_pages(resp)
            if total is None or page >= total:
                return
            page += 1

    def total_pages(self, response: CachedResponse) -> int | None:
        """Page count from a response, or None if not paginated."""
        return None
