"""UN Comtrade connector: bilateral trade flows.

The highest-value source in the project, because it populates the edges that
make the knowledge graph a graph rather than a decorated panel. Also the most
awkward one, and the constraints are worth stating because they shape the
connector:

* Entities arrive as **UN M49 numeric codes**, not ISO-3. The reference tables
  supply the mapping and, crucially, an `isGroup` flag marking aggregates.
* `partnerCode=0` is **World** -- a total, not a bilateral flow. Storing it as
  an edge would double-count every country's trade.
* The public preview endpoint caps a response at **500 rows** and rejects
  multi-period queries, so one request covers one reporter-year-flow.
* It rate-limits aggressively (HTTP 429 within a few rapid requests).
* Trade is reported **twice** -- once by the exporter, once by the importer --
  and the two rarely agree. Both are kept with the reporting side recorded;
  see `Relation.reported_by`.

Licensing: redistribution is RESTRICTED. Comtrade data can be cached and
analysed locally but never reaches `dataset/`; the licence gate enforces it.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import Any

from ..types import Layer, SourceId
from .base import DataSource, SeriesDescriptor
from .cache import CachedResponse

COMTRADE = SourceId("comtrade")

# Comtrade's own code for "World": an aggregate over all partners.
WORLD_CODE = 0

# Flow codes we ingest. Re-exports and re-imports are deliberately excluded:
# they overlap with X and M, and summing all four double-counts.
FLOW_EXPORT = "X"
FLOW_IMPORT = "M"


@dataclass(frozen=True, slots=True)
class ComtradeArea:
    """One reporter or partner from the reference tables."""

    code: int
    name: str
    iso3: str | None
    is_group: bool


@dataclass(frozen=True, slots=True)
class ComtradeRecord:
    """One raw bilateral flow, before harmonization."""

    reporter_code: int
    partner_code: int
    flow_code: str
    commodity: str
    year: int
    value_usd: float
    net_weight_kg: float | None
    is_aggregate: bool          # Aggregated over commodity codes (cmdCode=TOTAL)
    estimation_flag: int        # Comtrade's legacyEstimationFlag; 0 = direct


class ComtradeSource(DataSource):
    id = COMTRADE
    base_url = "https://comtradeapi.un.org"
    # Comtrade 429s within a few rapid requests. This is deliberately slow;
    # a sweep across ~200 reporters is a long unattended job either way.
    rate_limit_seconds = 2.0
    backoff_base = 5.0
    layers = frozenset({Layer.TRADE})

    PREVIEW = "public/v1/preview/C/A/HS"
    MAX_ROWS = 500  # The preview endpoint's hard cap.

    def catalog(self) -> Iterable[SeriesDescriptor]:
        """Comtrade offers flows, not named series."""
        return []

    # -- reference data ---------------------------------------------------

    def _areas(self, endpoint: str, prefix: str, *, refresh: bool = False) -> list[ComtradeArea]:
        resp = self.fetch(endpoint, {}, refresh=refresh)
        payload = resp.json()
        rows = payload.get("results") or payload.get("data") or payload
        out: list[ComtradeArea] = []
        for row in rows:
            iso3 = row.get(f"{prefix}CodeIsoAlpha3")
            # Comtrade marks non-country aggregates with a leading underscore
            # ("_AC" for Africa CAMEU region) as well as the isGroup flag.
            if iso3 and (len(iso3) != 3 or iso3.startswith("_")):
                iso3 = None
            out.append(
                ComtradeArea(
                    code=int(row[f"{prefix}Code"]),
                    name=str(row.get(f"{prefix}Desc") or row.get("text") or ""),
                    iso3=iso3,
                    is_group=bool(row.get("isGroup")),
                )
            )
        return out

    def reporters(self, *, refresh: bool = False) -> list[ComtradeArea]:
        return self._areas("files/v1/app/reference/Reporters.json", "reporter", refresh=refresh)

    def partners(self, *, refresh: bool = False) -> list[ComtradeArea]:
        return self._areas("files/v1/app/reference/partnerAreas.json", "Partner", refresh=refresh)

    def reporter_codes(self, *, refresh: bool = False) -> dict[str, int]:
        """ISO-3 -> the M49 code to use when *querying* that reporter.

        Not the inverse of `code_to_iso3`. Sixteen countries have several M49
        codes -- historical ones (East and West Germany) alongside the current
        one, and partner-only codes that no reporter uses. Inverting the merged
        map silently picks whichever came last, which for the USA yields 840
        (partner-only) rather than 842, and the query then returns nothing at
        all rather than failing loudly.
        """
        # Comtrade marks a discontinued entity in its NAME, not its code:
        # "USA and Puerto Rico (...1980)" sits alongside "USA", and
        # "Fed. Rep. of Germany (...1990)" alongside "Germany". Code order does
        # not identify the current one -- 841 is historical while 842 is
        # current -- so the marker is what to filter on.
        candidates: dict[str, list[ComtradeArea]] = {}
        for area in self.reporters(refresh=refresh):
            if not area.iso3 or area.is_group or area.code == WORLD_CODE:
                continue
            candidates.setdefault(area.iso3, []).append(area)

        out: dict[str, int] = {}
        for iso3, areas in candidates.items():
            current = [a for a in areas if "..." not in a.name]
            # Sort so the choice does not depend on response ordering.
            chosen = sorted(current or areas, key=lambda a: a.code)[0]
            out[iso3] = chosen.code
        return out

    def code_to_iso3(self, *, refresh: bool = False) -> dict[int, str]:
        """M49 numeric -> ISO-3, for real countries only.

        Aggregates are omitted rather than mapped, so a caller that looks up an
        aggregate gets a miss and skips the row instead of silently storing a
        regional total as a bilateral edge.
        """
        mapping: dict[int, str] = {}
        for area in (*self.reporters(refresh=refresh), *self.partners(refresh=refresh)):
            if area.iso3 and not area.is_group and area.code != WORLD_CODE:
                mapping[area.code] = area.iso3
        return mapping

    def _build_url(self, endpoint: str, params: dict[str, Any]) -> str:
        from urllib.parse import urlencode

        if not params:
            return f"{self.base_url}/{endpoint}"
        query = urlencode({k: v for k, v in params.items() if v is not None})
        return f"{self.base_url}/{endpoint}?{query}"

    # -- flows -------------------------------------------------------------

    def flows(
        self,
        reporter: int,
        year: int,
        *,
        flow: str = FLOW_EXPORT,
        commodity: str = "TOTAL",
        refresh: bool = False,
    ) -> Iterator[tuple[ComtradeRecord, CachedResponse]]:
        """Bilateral flows for one reporter, year and direction.

        One request per reporter-year-flow: the preview endpoint rejects
        multi-period queries and caps responses at 500 rows, so batching buys
        nothing and risks silent truncation.
        """
        # Comtrade splits each partner across customs procedure, second
        # partner, and mode of transport. Unconstrained, Germany's 201 trading
        # partners become 500+ rows -- past the response cap, so the partner
        # list truncates AND the surviving rows double-count. Pinning all three
        # to their aggregate code gives exactly one row per partner (verified:
        # DEU 2022 returns 234 rows for 234 partners, zero duplicates).
        params = {
            "reporterCode": reporter,
            "period": year,
            "cmdCode": commodity,
            "flowCode": flow,
            "customsCode": "C00",   # All customs procedures
            "partner2Code": 0,      # World, i.e. no second partner split
            "motCode": 0,           # All modes of transport
        }
        resp = self.fetch(self.PREVIEW, params, refresh=refresh)
        payload = resp.json()
        rows = payload.get("data") or []

        if len(rows) >= self.MAX_ROWS:
            # Silent truncation is the failure mode that matters here: a
            # partial partner list looks like a complete one and would
            # understate a country's trade network.
            raise ValueError(
                f"comtrade returned {len(rows)} rows for reporter={reporter} "
                f"year={year} flow={flow}, at or above the {self.MAX_ROWS}-row "
                f"cap; the partner list may be truncated"
            )

        for row in rows:
            value = row.get("primaryValue")
            if value is None:
                continue
            weight = row.get("netWgt")
            yield (
                ComtradeRecord(
                    reporter_code=int(row["reporterCode"]),
                    partner_code=int(row["partnerCode"]),
                    flow_code=str(row.get("flowCode") or flow),
                    commodity=str(row.get("cmdCode") or commodity),
                    year=int(row.get("refYear") or year),
                    value_usd=float(value),
                    net_weight_kg=float(weight) if weight else None,
                    is_aggregate=bool(row.get("isAggregate")),
                    estimation_flag=int(row.get("legacyEstimationFlag") or 0),
                ),
                resp,
            )
