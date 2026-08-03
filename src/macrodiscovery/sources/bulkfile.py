"""Connectors for sources published as a single bulk file.

Several high-value open datasets are not APIs: OWID, Ember, and Penn World
Table each publish one large file, versioned by upstream release. Fetching is
therefore trivial and the work is all in harmonization -- which is where it
belongs (`docs/specs/data-sources.md` section 1).

These share `BulkFileSource` rather than each reimplementing download and
caching. The file lands in the raw cache verbatim, exactly like an API
response, so provenance and reproducibility work identically.
"""

from __future__ import annotations

import csv
import io
from collections.abc import Iterable, Iterator
from typing import Any

from ..types import Layer, SourceId
from .base import DataSource, SeriesDescriptor
from .cache import CachedResponse

OWID_ENERGY = SourceId("owid_energy")
OWID_CO2 = SourceId("owid_co2")
EMBER = SourceId("ember")
PWT = SourceId("pwt")


class BulkFileSource(DataSource):
    """A source that publishes one file rather than an API.

    `fetch_bulk()` caches the whole file under a stable pseudo-endpoint, so a
    second run is served from disk and the dataset is reproducible offline.
    """

    file_url: str = ""
    endpoint_name: str = "bulk"

    def catalog(self) -> Iterable[SeriesDescriptor]:
        """Columns of the bulk file become series descriptors."""
        return []

    def fetch_bulk(self, *, refresh: bool = False) -> CachedResponse:
        return self.fetch(self.endpoint_name, {"url": self.file_url}, refresh=refresh)

    def _build_url(self, endpoint: str, params: dict[str, Any]) -> str:
        # The URL *is* the parameter for a bulk file; ignore query encoding.
        return str(params["url"])

    def rows(self, *, refresh: bool = False) -> Iterator[dict[str, str]]:
        """Parse the cached file as CSV."""
        resp = self.fetch_bulk(refresh=refresh)
        text = resp.body.decode("utf-8", errors="replace")
        yield from csv.DictReader(io.StringIO(text))


class OWIDEnergySource(BulkFileSource):
    """Our World in Data energy dataset.

    OWID compiles upstream sources (Ember, EI Statistical Review), so
    provenance must record the upstream origin as well as OWID -- otherwise a
    cross-source check might unknowingly compare a source with itself.
    """

    id = OWID_ENERGY
    base_url = ""
    layers = frozenset({Layer.PHYSICAL, Layer.ENVIRONMENT})
    file_url = (
        "https://raw.githubusercontent.com/owid/energy-data/master/owid-energy-data.csv"
    )
    endpoint_name = "owid-energy-data.csv"
    rate_limit_seconds = 0.0


class OWIDCO2Source(BulkFileSource):
    """Our World in Data CO2 and greenhouse gas dataset."""

    id = OWID_CO2
    base_url = ""
    layers = frozenset({Layer.ENVIRONMENT})
    file_url = "https://raw.githubusercontent.com/owid/co2-data/master/owid-co2-data.csv"
    endpoint_name = "owid-co2-data.csv"
    rate_limit_seconds = 0.0


class EmberSource(BulkFileSource):
    """Ember yearly electricity data: generation, capacity, emissions by fuel."""

    id = EMBER
    base_url = ""
    layers = frozenset({Layer.PHYSICAL, Layer.ENVIRONMENT})
    file_url = (
        "https://storage.googleapis.com/emb-prod-bkt-publicdata/public-downloads/"
        "yearly_full_release_long_format.csv"
    )
    endpoint_name = "ember-yearly-long.csv"
    rate_limit_seconds = 0.0


class PWTSource(BulkFileSource):
    """Penn World Table 10.01, the production layer's core.

    TFP, capital stock, and labour share are not well covered elsewhere.
    Published as Stata format; parsing needs pandas' Stata reader rather than
    the CSV path above.
    """

    id = PWT
    base_url = ""
    layers = frozenset({Layer.PRODUCTION, Layer.MONETARY})
    file_url = "https://dataverse.nl/api/access/datafile/354098"
    endpoint_name = "pwt1001.dta"
    rate_limit_seconds = 0.0

    def frame(self, *, refresh: bool = False):  # type: ignore[no-untyped-def]
        """The table as a DataFrame."""
        import pandas as pd

        resp = self.fetch_bulk(refresh=refresh)
        return pd.read_stata(io.BytesIO(resp.body))
