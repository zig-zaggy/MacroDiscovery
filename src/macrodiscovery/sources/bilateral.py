"""Connectors for bilateral flow matrices: remittances and migrant stocks.

Two more edge kinds for the graph, both free and both published as a single
dataset rather than a query API:

* **KNOMAD bilateral remittances** (World Bank), served through the Data360
  API. REF_AREA is the SENDING country and COMP_BREAKDOWN_1 the receiving
  one, verified against known corridors (USA->MEX 2021 = 52,595, the widely
  cited ~$52.6B; IND->BGD = 5,747). Values are current-USD millions.
* **UN DESA International Migrant Stock** (2024 revision), one Excel file.
  Table 1 is long-format: one row per destination-origin pair, year columns
  1990-2024 in five-year steps. Location codes are UN M49 numerics -- the
  same code system Comtrade uses, so the existing M49->ISO3 mapping applies.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import Any

from ..types import Layer, SourceId
from .base import DataSource, SeriesDescriptor
from .bulkfile import BulkFileSource

KNOMAD = SourceId("knomad_remittances")
UNDESA_IMS = SourceId("undesa_migrant_stock")


class KnomadRemittancesSource(DataSource):
    """Bilateral remittance estimates via the World Bank Data360 API."""

    id = KNOMAD
    base_url = "https://data360api.worldbank.org"
    layers = frozenset({Layer.MONETARY, Layer.COMPOSITION})
    rate_limit_seconds = 0.5
    PAGE = 1000

    def catalog(self) -> Iterable[SeriesDescriptor]:
        return []

    def rows(self, *, refresh: bool = False) -> Iterator[dict[str, Any]]:
        """Every bilateral estimate, paged through the API."""
        skip = 0
        while True:
            resp = self.fetch(
                "data360/data",
                {
                    "DATABASE_ID": "WB_KNOMAD",
                    "INDICATOR": "WB_KNOMAD_BRE",
                    "skip": skip,
                    "top": self.PAGE,
                },
                refresh=refresh,
            )
            payload = resp.json()
            rows = payload.get("value") or []
            for row in rows:
                yield row, resp  # type: ignore[misc]
            total = int(payload.get("count") or 0)
            skip += len(rows)
            if not rows or skip >= total:
                return


class UNDESAMigrantStockSource(BulkFileSource):
    """UN DESA International Migrant Stock 2024: bilateral stocks by origin.

    Stocks, not flows: persons born in the origin living in the destination
    at mid-year. The distinction matters for interpretation and is recorded
    in the unit basis.
    """

    id = UNDESA_IMS
    base_url = ""
    layers = frozenset({Layer.COMPOSITION})
    file_url = (
        "https://www.un.org/development/desa/pd/sites/"
        "www.un.org.development.desa.pd/files/"
        "undesa_pd_2024_ims_stock_by_sex_destination_and_origin.xlsx"
    )
    endpoint_name = "undesa_pd_2024_ims_bilateral.xlsx"
    rate_limit_seconds = 0.0
    version = "2024 revision"
