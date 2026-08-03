"""The connector contract.

Connectors fetch and cache verbatim. They never clean, never interpolate, never
unit-convert -- all transformation happens in the harmonizer, where it is
recorded in provenance. A connector that quietly fixes a unit makes that change
invisible and unreproducible.

See `docs/specs/data-sources.md` section 1.
"""

from __future__ import annotations

import ssl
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


def _ssl_context() -> ssl.SSLContext:
    """A context with a working CA bundle.

    Python's default store is empty on some Windows installs, which makes every
    HTTPS source fail with a certificate error. certifi supplies the roots;
    verification is never disabled, since a source that cannot be verified is a
    source whose data we cannot trust.
    """
    try:
        import certifi

        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


SSL_CONTEXT = _ssl_context()

# Some hosts reject the default urllib agent outright.
USER_AGENT = "MacroDiscovery/0.1 (research; +https://github.com/zig-zaggy/MacroDiscovery)"


class DataSource(ABC):
    """Base connector. Handles caching, retry, and rate limiting.

    With a dozen-plus sources planned, shared behaviour here earns its keep
    quickly; subclasses implement only their API's specifics.
    """

    id: SourceId
    layers: frozenset[Layer]
    base_url: str
    rate_limit_seconds: float = 0.0
    backoff_base: float = 1.0  # Seconds; doubles per retry, capped at 60.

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
        cache_params = self._cache_params(params)
        fp = fingerprint(str(self.id), endpoint, cache_params)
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
                req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
                with urllib.request.urlopen(req, timeout=120, context=SSL_CONTEXT) as resp:
                    body = resp.read()
                return self.cache.put(str(self.id), endpoint, cache_params, body)
            except urllib.error.HTTPError as exc:
                last_error = exc
                # 4xx is our fault and will not improve with retrying; 5xx and
                # 429 are the server's and usually will. Public data APIs go
                # down for minutes at a time, and a long sweep must ride that
                # out rather than abandon a thousand indicators.
                if exc.code < 500 and exc.code != 429:
                    raise FetchError(f"{self.id}: {url} -> HTTP {exc.code}") from exc
                if attempt < retries - 1:
                    time.sleep(min(2**attempt * self.backoff_base, 60.0))
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                last_error = exc
                if attempt < retries - 1:
                    time.sleep(min(2**attempt * self.backoff_base, 60.0))
        raise FetchError(f"{self.id}: {url} failed after {retries} attempts: {last_error}")

    def _cache_params(self, params: dict[str, Any]) -> dict[str, Any]:
        """Params that identify a request for caching.

        Overridden by sources whose requests carry a secret: an API key is not
        part of a request's identity, and must never be written to cache
        metadata on disk.
        """
        return params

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
