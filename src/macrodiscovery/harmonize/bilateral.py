"""Harmonize bilateral remittances and migrant stocks into relations.

Direction conventions, stated because getting either backwards corrupts the
graph silently:

* **REMITS_TO**: source SENDS money to target. KNOMAD's REF_AREA is the
  sender (verified against the USA->MEX corridor).
* **MIGRATES_TO**: source is the country of BIRTH, target the country of
  residence -- an edge pointing the way the people moved. Values are stocks
  (persons at mid-year), recorded in the unit basis; a stock is not a flow
  and treating it as one double-counts every cohort that stayed.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from datetime import date
from typing import Any

from ..registry.entities import EntityRegistry
from ..sources.bilateral import KNOMAD, UNDESA_IMS, UNDESAMigrantStockSource
from ..sources.cache import CachedResponse, fingerprint
from ..types import (
    EntityId,
    Period,
    Provenance,
    Relation,
    RelationKind,
    Unit,
)

USD_MILLIONS = Unit("currency", "USD", 1e6, "current")
PERSONS_STOCK = Unit("count", None, 1.0, "stock")

# The KNOMAD release this API state corresponds to; data360 does not expose
# a release date per row.
KNOMAD_RELEASED = date(2022, 12, 1)
UNDESA_RELEASED = date(2025, 1, 1)  # IMS 2024 revision published January 2025


@dataclass
class BilateralStats:
    seen: int = 0
    emitted: int = 0
    unresolved: int = 0
    non_positive: int = 0

    def summary(self) -> str:
        return (
            f"{self.emitted:,}/{self.seen:,} relations emitted "
            f"({self.unresolved:,} unresolvable areas, "
            f"{self.non_positive:,} non-positive values dropped)"
        )


class RemittancesHarmonizer:
    """KNOMAD Data360 rows -> REMITS_TO relations."""

    PREFIX = "WB_KNOMAD_"

    def __init__(self, entities: EntityRegistry) -> None:
        self.entities = entities
        self.stats = BilateralStats()

    def harmonize(
        self, rows: Any  # Iterator of (row_dict, CachedResponse)
    ) -> list[Relation]:
        out: list[Relation] = []
        for row, resp in rows:
            self.stats.seen += 1
            rel = self._one(row, resp)
            if rel is not None:
                self.stats.emitted += 1
                out.append(rel)
        return out

    def _one(self, row: dict[str, Any], resp: CachedResponse) -> Relation | None:
        sender_code = str(row.get("REF_AREA") or "")
        receiver_raw = str(row.get("COMP_BREAKDOWN_1") or "")
        receiver_code = receiver_raw.removeprefix(self.PREFIX)
        sender_ent = self.entities.get(sender_code)
        receiver_ent = self.entities.get(receiver_code)
        # COUNTRY-kind only, checked explicitly: WLD is not an unknown code,
        # it is a known AGGREGATE entity, and resolve() happily returns it.
        # A world-total edge would double-count every corridor.
        if (
            sender_ent is None or receiver_ent is None
            or not sender_ent.is_country or not receiver_ent.is_country
            or sender_ent.id == receiver_ent.id
        ):
            self.stats.unresolved += 1
            return None
        sender, receiver = sender_ent.id, receiver_ent.id
        try:
            value = float(row["OBS_VALUE"])
            year = int(row["TIME_PERIOD"])
        except (KeyError, TypeError, ValueError):
            self.stats.unresolved += 1
            return None
        if value <= 0:
            self.stats.non_positive += 1
            return None
        return Relation(
            source=EntityId(sender),
            target=EntityId(receiver),
            kind=RelationKind.REMITS_TO,
            period=Period.annual(year),
            value=value,
            unit=USD_MILLIONS,
            released_at=KNOMAD_RELEASED,
            provenance=Provenance(
                source=KNOMAD,
                source_series="WB_KNOMAD_BRE",
                retrieved_at=resp.retrieved_at,
                request_fingerprint=fingerprint(str(KNOMAD), resp.endpoint, resp.params),
                raw_cache_ref=f"{KNOMAD}/{resp.fingerprint}",
            ),
        )


class MigrantStockHarmonizer:
    """UN DESA IMS Table 1 -> MIGRATES_TO relations (stocks)."""

    HEADER_ROW = 11  # 1-based row holding "Index", ..., year columns
    SHEET = "Table 1"  # Both sexes; Tables 2/3 split by sex

    def __init__(
        self, entities: EntityRegistry, m49_to_iso3: dict[int, str]
    ) -> None:
        self.entities = entities
        self.m49 = m49_to_iso3
        self.stats = BilateralStats()

    def harmonize(self, source: UNDESAMigrantStockSource) -> list[Relation]:
        import openpyxl

        resp = source.fetch_bulk()
        wb = openpyxl.load_workbook(io.BytesIO(resp.body), read_only=True)
        ws = wb[self.SHEET]
        rows = ws.iter_rows(min_row=self.HEADER_ROW, values_only=True)
        header = [str(h) if h is not None else "" for h in next(rows)]
        dest_code_col = header.index("Location code of destination")
        origin_code_col = header.index("Location code of origin")
        year_cols = [
            (i, int(h)) for i, h in enumerate(header) if h.strip().isdigit()
        ]
        prov = Provenance(
            source=UNDESA_IMS,
            source_series=f"{self.SHEET}:both_sexes",
            source_release=source.version,
            retrieved_at=resp.retrieved_at,
            request_fingerprint=fingerprint(str(UNDESA_IMS), resp.endpoint, resp.params),
            raw_cache_ref=f"{UNDESA_IMS}/{resp.fingerprint}",
        )

        out: list[Relation] = []
        for row in rows:
            self.stats.seen += 1
            try:
                dest_m49 = int(row[dest_code_col])   # type: ignore[arg-type]
                origin_m49 = int(row[origin_code_col])  # type: ignore[arg-type]
            except (TypeError, ValueError):
                self.stats.unresolved += 1
                continue
            dest_iso = self.m49.get(dest_m49)
            origin_iso = self.m49.get(origin_m49)
            if dest_iso is None or origin_iso is None:
                # Regional aggregates (codes like 900) resolve to nothing,
                # which is correct: they are sums of the country rows.
                self.stats.unresolved += 1
                continue
            dest_ent = self.entities.get(dest_iso)
            origin_ent = self.entities.get(origin_iso)
            if (
                dest_ent is None or origin_ent is None
                or not dest_ent.is_country or not origin_ent.is_country
                or dest_ent.id == origin_ent.id
            ):
                self.stats.unresolved += 1
                continue
            dest, origin = dest_ent.id, origin_ent.id
            for col, year in year_cols:
                value = row[col]
                if value is None:
                    continue
                try:
                    persons = float(value)
                except (TypeError, ValueError):
                    continue
                if persons <= 0:
                    self.stats.non_positive += 1
                    continue
                out.append(Relation(
                    source=EntityId(origin),
                    target=EntityId(dest),
                    kind=RelationKind.MIGRATES_TO,
                    period=Period.annual(year),
                    value=persons,
                    unit=PERSONS_STOCK,
                    released_at=UNDESA_RELEASED,
                    provenance=prov,
                ))
                self.stats.emitted += 1
        wb.close()
        return out
