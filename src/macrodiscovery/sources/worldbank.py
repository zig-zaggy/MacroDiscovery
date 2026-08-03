"""World Bank WDI connector.

The breadth backbone: no API key, ~1,400 indicators, ~200 countries, back to
1960. Three traps this connector is careful about, all documented in
`docs/specs/data-sources.md` section 3:

* Responses mix countries with aggregates (EU, OECD, income groups, "World") in
  one payload. Aggregates are identified here and tagged, never silently mixed
  into a country-level panel.
* Coverage is deeply unbalanced across time.
* Currency series come in current US$, constant US$, current LCU and PPP
  variants that are distinct indicators, never interchangeable.

Returns raw records only. Interpretation happens in the harmonizer.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import Any

from ..types import Layer, SourceId
from .base import DataSource, SeriesDescriptor
from .cache import CachedResponse

WORLDBANK = SourceId("worldbank")

# The World Bank marks aggregates by putting them in the "Aggregates" region.
AGGREGATE_REGION = "Aggregates"


@dataclass(frozen=True, slots=True)
class WBRecord:
    """One raw WDI observation, before harmonization."""

    indicator: str
    country_iso3: str
    country_name: str
    date: str
    value: float | None
    obs_status: str
    decimal: int
    unit: str
    last_updated: str | None


@dataclass(frozen=True, slots=True)
class WBEntity:
    """One entity from the country endpoint, with its aggregate marking."""

    iso3: str
    iso2: str
    name: str
    region: str
    income_level: str
    is_aggregate: bool


class WorldBankSource(DataSource):
    id = WORLDBANK
    base_url = "https://api.worldbank.org/v2"
    rate_limit_seconds = 0.2
    layers = frozenset(
        {
            Layer.MONETARY,
            Layer.PRODUCTION,
            Layer.COMPOSITION,
            Layer.ENVIRONMENT,
            Layer.HEALTH,
            Layer.INNOVATION,
            Layer.INSTITUTIONS,
            Layer.FINANCIAL,
        }
    )

    PER_PAGE = 1000

    def catalog(self, *, refresh: bool = False) -> Iterable[SeriesDescriptor]:
        """Every WDI indicator the API lists.

        Roughly 1,500 entries; this is what makes a wide sweep possible without
        naming each series in advance.
        """
        for resp in self.fetch_paginated(
            "indicator", {"format": "json", "per_page": self.PER_PAGE}, refresh=refresh
        ):
            payload = resp.json()
            if len(payload) < 2 or not payload[1]:
                continue
            for row in payload[1]:
                yield SeriesDescriptor(
                    native_id=row["id"],
                    name=row["name"],
                    source=self.id,
                    unit_hint=row.get("unit") or "",
                    description=(row.get("sourceNote") or "")[:2000],
                    extra={
                        "source": (row.get("source") or {}).get("value"),
                        "topics": [t.get("value") for t in row.get("topics") or []],
                    },
                )

    def entities(self, *, refresh: bool = False) -> list[WBEntity]:
        """All entities, with aggregates marked.

        The aggregate flag matters: 78 of ~295 entries are aggregates, and
        including them in a cross-country panel is the easiest way to
        contaminate it.
        """
        out: list[WBEntity] = []
        for resp in self.fetch_paginated(
            "country", {"format": "json", "per_page": self.PER_PAGE}, refresh=refresh
        ):
            payload = resp.json()
            if len(payload) < 2 or not payload[1]:
                continue
            for row in payload[1]:
                region = (row.get("region") or {}).get("value", "").strip()
                out.append(
                    WBEntity(
                        iso3=row["id"],
                        iso2=row.get("iso2Code", ""),
                        name=row["name"].strip(),
                        region=region,
                        income_level=(row.get("incomeLevel") or {}).get("value", "").strip(),
                        is_aggregate=region == AGGREGATE_REGION,
                    )
                )
        return out

    def series(
        self,
        indicator: str,
        *,
        entities: str = "all",
        start: int | None = None,
        end: int | None = None,
        refresh: bool = False,
    ) -> Iterator[tuple[WBRecord, CachedResponse]]:
        """Observations for one indicator.

        Yields each record with the response it came from, so the harmonizer can
        build provenance pointing at the exact cached payload.
        """
        params: dict[str, Any] = {"format": "json", "per_page": self.PER_PAGE}
        if start is not None or end is not None:
            params["date"] = f"{start or 1960}:{end or 2100}"

        endpoint = f"country/{entities}/indicator/{indicator}"
        for resp in self.fetch_paginated(endpoint, params, refresh=refresh):
            payload = resp.json()
            if len(payload) < 2 or not payload[1]:
                continue
            last_updated = payload[0].get("lastupdated")
            for row in payload[1]:
                yield (
                    WBRecord(
                        indicator=row["indicator"]["id"],
                        country_iso3=row.get("countryiso3code") or "",
                        country_name=(row.get("country") or {}).get("value", ""),
                        date=row["date"],
                        value=row["value"],
                        obs_status=row.get("obs_status") or "",
                        decimal=row.get("decimal") or 0,
                        unit=row.get("unit") or "",
                        last_updated=last_updated,
                    ),
                    resp,
                )

    def series_csv(
        self, indicator: str, *, refresh: bool = False
    ) -> Iterator[tuple[WBRecord, CachedResponse]]:
        """Observations via the bulk CSV download rather than the JSON API.

        One request per indicator instead of ~18 paginated ones, and the two
        endpoints fail independently -- the CSV service stayed up through a
        JSON-API outage that would otherwise have stalled a full sweep.

        The CSV is wide (one column per year) and carries its release date in a
        "Last Updated Date" preamble row, which is used for `released_at`.
        """
        import csv
        import io
        import zipfile

        resp = self.fetch(
            f"csv/{indicator}",
            {"downloadformat": "csv", "indicator": indicator},
            refresh=refresh,
        )
        try:
            archive = zipfile.ZipFile(io.BytesIO(resp.body))
        except zipfile.BadZipFile as exc:
            raise ValueError(f"{indicator}: response was not a zip archive") from exc

        names = [n for n in archive.namelist() if n.startswith("API_")]
        if not names:
            raise ValueError(f"{indicator}: no data file in archive")

        text = archive.read(names[0]).decode("utf-8-sig", errors="replace")

        # The preamble varies: usually four lines, but blank lines and an
        # optional "Last Updated Date" row move it. Scan for the header rather
        # than assuming a fixed offset.
        lines = text.splitlines()
        header_idx = -1
        last_updated: str | None = None
        for i, line in enumerate(lines[:12]):
            if line.startswith('"Last Updated Date"'):
                parts = next(csv.reader([line]), [])
                if len(parts) > 1 and parts[1].strip():
                    last_updated = parts[1].strip()
            if line.startswith('"Country Name"') or line.startswith("Country Name,"):
                header_idx = i
                break
        if header_idx < 0:
            raise ValueError(f"{indicator}: no header row found in {names[0]}")

        reader = csv.reader(io.StringIO("\n".join(lines[header_idx:])))
        header = next(reader, [])
        if not header:
            raise ValueError(f"{indicator}: empty header row")

        year_cols = [(i, c) for i, c in enumerate(header) if c.strip().isdigit()]

        # Some archived CSVs ship more than one row per country -- the same
        # entity appearing twice with differently scaled values (Andorra's
        # rural-access figure appears as both 100 and 1580). Storing both
        # would put two contradictory values in the panel for one cell, and
        # nothing downstream could tell which was meant. Keep the first and
        # count the rest, so the conflict is reported rather than absorbed.
        seen_entities: set[str] = set()
        self.duplicate_rows: int = 0

        for row in reader:
            if len(row) < 4:
                continue
            iso3 = row[1].strip()
            if iso3 in seen_entities:
                self.duplicate_rows += 1
                continue
            seen_entities.add(iso3)
            for idx, year in year_cols:
                if idx >= len(row):
                    continue
                raw = row[idx].strip()
                if not raw:
                    continue
                try:
                    value = float(raw)
                except ValueError:
                    continue
                yield (
                    WBRecord(
                        indicator=indicator,
                        country_iso3=iso3,
                        country_name=row[0].strip(),
                        date=year.strip(),
                        value=value,
                        obs_status="",
                        decimal=0,
                        unit="",
                        last_updated=last_updated,
                    ),
                    resp,
                )

    def _build_url(self, endpoint: str, params: dict[str, Any]) -> str:
        if endpoint.startswith("csv/"):
            indicator = params["indicator"]
            return (
                f"https://api.worldbank.org/v2/en/indicator/{indicator}"
                f"?downloadformat=csv"
            )
        return super()._build_url(endpoint, params)

    def total_pages(self, response: CachedResponse) -> int | None:
        payload = response.json()
        if isinstance(payload, list) and payload and isinstance(payload[0], dict):
            pages = payload[0].get("pages")
            return int(pages) if pages else None
        return None
