"""Harmonize CEPII Gravity into relations: geography, ties, and WTO years.

Two very different products come out of one file:

**Pair attributes** (distance, contiguity, common official language, colonial
ties) are near-static facts about geography and history. They are stored once,
at `STATIC_YEAR`, rather than materialised per year -- 62,000 pairs times 73
years times four kinds would be 18M rows restating that France has not moved.
Callers read them without a year filter; `STATIC_YEAR` is a storage
convention, not a claim that the Channel appeared in 2020.

**WTO membership** is genuinely time-scoped and arrives here as data
(`wto_o` per country-year), which is why the curated-memberships module
deliberately left it out: 164 accession dates are data in this file and
recollection anywhere else.

Both reporting conventions in the source are respected: gravity rows exist in
both (i,j) and (j,i) orientations, and symmetric attributes are stored in
both so `RelationStore.adjacency` sees a full matrix.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, date, datetime

import pandas as pd

from ..registry.entities import EntityRegistry
from ..sources.bulkfile import CEPII, CEPIIGravitySource
from ..sources.cache import fingerprint
from ..types import (
    EntityId,
    Period,
    Provenance,
    Relation,
    RelationKind,
    Transformation,
    Unit,
)

# The storage year for near-static pair attributes. A convention, documented
# above, not a vintage: CEPII V202211's pair attributes are as-of its 2020
# terminal year.
STATIC_YEAR = 2020

# The columns this harmonizer consumes; requesting only these keeps the
# 3.7M x 87 table out of memory.
COLUMNS = [
    "year", "iso3_o", "iso3_d",
    "dist", "contig", "comlang_off", "col_dep_ever", "wto_o",
]

KM = Unit("length", None, 1000.0)   # Values are kilometres; base unit metres
BINARY = Unit("index")
MEMBERSHIP = Unit("membership")

RELEASED = date(2022, 11, 1)  # Gravity V202211's release


@dataclass
class CepiiStats:
    pairs: int = 0
    unresolved: int = 0
    emitted: int = 0
    wto_member_years: int = 0

    def summary(self) -> str:
        return (
            f"{self.emitted:,} relations from {self.pairs:,} pairs "
            f"({self.unresolved:,} pairs with unresolvable entities dropped); "
            f"{self.wto_member_years:,} WTO member-years"
        )


class CepiiHarmonizer:
    """Gravity rows -> pair-attribute and WTO-membership relations."""

    def __init__(self, entities: EntityRegistry) -> None:
        self.entities = entities
        self.stats = CepiiStats()

    def harmonize(self, source: CEPIIGravitySource) -> list[Relation]:
        df = source.frame(COLUMNS)
        resp = source.fetch_bulk()
        now = datetime.now(UTC)
        prov_common = {
            "source": CEPII,
            "retrieved_at": resp.retrieved_at,
            "request_fingerprint": fingerprint(str(CEPII), resp.endpoint, resp.params),
            "raw_cache_ref": f"{CEPII}/{resp.fingerprint}",
            "source_release": source.version,
        }

        out: list[Relation] = []
        out.extend(self._pair_attributes(df, prov_common, now))
        out.extend(self._wto_memberships(df, prov_common, now))
        return out

    # -- pair attributes -------------------------------------------------

    def _pair_attributes(
        self, df: pd.DataFrame, prov: dict, now: datetime
    ) -> list[Relation]:
        # One row per pair: the latest year the pair appears with a distance.
        pairs = (
            df.dropna(subset=["dist"])
            .sort_values("year")
            .drop_duplicates(subset=["iso3_o", "iso3_d"], keep="last")
        )
        self.stats.pairs = len(pairs)

        kinds: list[tuple[str, RelationKind, Unit]] = [
            ("dist", RelationKind.DISTANCE, KM),
            ("contig", RelationKind.ADJACENT_TO, BINARY),
            ("comlang_off", RelationKind.SHARES_LANGUAGE, BINARY),
            ("col_dep_ever", RelationKind.COLONIAL_TIE, BINARY),
        ]
        out: list[Relation] = []
        for row in pairs.itertuples(index=False):
            src = self.entities.resolve(str(row.iso3_o))
            tgt = self.entities.resolve(str(row.iso3_d))
            if src is None or tgt is None or src == tgt:
                self.stats.unresolved += 1
                continue
            for column, kind, unit in kinds:
                value = getattr(row, column)
                if pd.isna(value):
                    continue
                if unit is BINARY and not float(value):
                    # A binary edge exists or it does not; storing explicit
                    # zeros would make "no shared border" 60,000 rows.
                    continue
                out.append(Relation(
                    source=EntityId(src),
                    target=EntityId(tgt),
                    kind=kind,
                    period=Period.annual(STATIC_YEAR),
                    value=float(value),
                    unit=unit,
                    released_at=RELEASED,
                    provenance=Provenance(
                        source_series=column,
                        transformations=(
                            Transformation(
                                kind="static_pair_attribute",
                                detail=(
                                    f"near-static attribute stored at "
                                    f"{STATIC_YEAR} by convention"
                                ),
                                applied_at=now,
                            ),
                        ),
                        **prov,
                    ),
                ))
                self.stats.emitted += 1
        return out

    # -- WTO membership --------------------------------------------------

    def _wto_memberships(
        self, df: pd.DataFrame, prov: dict, now: datetime
    ) -> list[Relation]:
        member_years = (
            df[df["wto_o"] == 1][["iso3_o", "year"]]
            .drop_duplicates()
            .sort_values(["iso3_o", "year"])
        )
        out: list[Relation] = []
        for row in member_years.itertuples(index=False):
            src = self.entities.resolve(str(row.iso3_o))
            if src is None:
                continue
            out.append(Relation(
                source=EntityId(src),
                target=EntityId("WTO"),
                kind=RelationKind.MEMBER_OF,
                period=Period.annual(int(row.year)),
                value=1.0,
                unit=MEMBERSHIP,
                released_at=RELEASED,
                provenance=Provenance(
                    source_series="wto_o",
                    **prov,
                ),
            ))
            self.stats.wto_member_years += 1
        self.stats.emitted += self.stats.wto_member_years
        return out
