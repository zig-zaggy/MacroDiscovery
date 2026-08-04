"""Harmonize Comtrade flows into canonical Relations.

The first harmonizer that produces edges rather than observations. Three
decisions here carry most of the weight:

**Direction is normalised to the flow.** A reporter's export to a partner is
stored as ``reporter -> partner``; a reporter's *import* from a partner is the
same physical flow seen from the other end, so it is stored as
``partner -> reporter``. Without this, imports and exports would point opposite
ways and any network built from the mix would be incoherent.

**Both reporting sides are kept.** Germany's reported exports to France and
France's reported imports from Germany describe one flow and rarely agree.
`reported_by` records which side said so, and reconciliation is left to the
query. Averaging at ingestion would destroy a signal that tracks smuggling,
transfer pricing and statistical capacity.

**Aggregates are dropped, not mapped.** `partnerCode=0` is World; regional
groupings carry `isGroup`. Storing either as a bilateral edge would
double-count every country's trade.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, date, datetime

from ..registry.entities import EntityRegistry
from ..sources.cache import CachedResponse, fingerprint
from ..sources.comtrade import COMTRADE, WORLD_CODE, ComtradeRecord
from ..types import (
    CommodityId,
    EntityId,
    Flag,
    Period,
    Provenance,
    Relation,
    RelationKind,
    Transformation,
    Unit,
)

USD = Unit("currency", "USD", 1.0, "current")


@dataclass
class ComtradeStats:
    seen: int = 0
    emitted: int = 0
    world_rows: int = 0
    unknown_area: int = 0
    self_trade: int = 0
    zero_value: int = 0

    def summary(self) -> str:
        return (
            f"{self.emitted}/{self.seen} relations emitted "
            f"(dropped: {self.world_rows} world totals, "
            f"{self.unknown_area} unmapped areas, {self.self_trade} self-trade, "
            f"{self.zero_value} zero-value)"
        )


class ComtradeHarmonizer:
    """Turns Comtrade records into `Relation`s with full provenance."""

    def __init__(
        self,
        entities: EntityRegistry,
        code_to_iso3: dict[int, str],
        *,
        released_at: date | None = None,
    ) -> None:
        self.entities = entities
        self.code_to_iso3 = code_to_iso3
        self.released_at = released_at
        self.stats = ComtradeStats()

    def harmonize(
        self, records: Iterator[tuple[ComtradeRecord, CachedResponse]]
    ) -> Iterator[Relation]:
        for rec, resp in records:
            self.stats.seen += 1
            rel = self._one(rec, resp)
            if rel is not None:
                self.stats.emitted += 1
                yield rel

    def _one(self, rec: ComtradeRecord, resp: CachedResponse) -> Relation | None:
        if rec.partner_code == WORLD_CODE or rec.reporter_code == WORLD_CODE:
            self.stats.world_rows += 1
            return None

        reporter_iso = self.code_to_iso3.get(rec.reporter_code)
        partner_iso = self.code_to_iso3.get(rec.partner_code)
        if reporter_iso is None or partner_iso is None:
            # An unmapped code is an aggregate or a historical area. Dropping
            # it is right: mapping it to something plausible would invent an
            # edge that does not exist.
            self.stats.unknown_area += 1
            return None

        reporter = self.entities.resolve(reporter_iso)
        partner = self.entities.resolve(partner_iso)
        if reporter is None or partner is None:
            self.stats.unknown_area += 1
            return None
        if reporter == partner:
            self.stats.self_trade += 1
            return None
        if rec.value_usd <= 0:
            # A zero flow is the absence of trade, not a measured zero.
            self.stats.zero_value += 1
            return None

        # Normalise direction to the physical flow. An import reported by the
        # importer is the same flow as the exporter's export, seen from the
        # other end.
        if rec.flow_code == "M":
            source, target = partner, reporter
        else:
            source, target = reporter, partner

        # Comtrade's provenance markers are not straightforward, and guessing
        # at them would assert something the source does not actually say.
        #
        # `isReported` is False on every TOTAL row simply because TOTAL is an
        # aggregate over commodity codes -- it says nothing about whether the
        # underlying figure was reported or imputed.
        #
        # `legacyEstimationFlag` does vary meaningfully (Germany 2022: 340 rows
        # at 4, 160 at 0), so it carries information, but its code list is not
        # documented in the public API and 4 appears on nearly every US TOTAL
        # row. Rather than translate an undocumented code into a claim about
        # measurement quality, the raw value is preserved in provenance where a
        # researcher can see it, and no ESTIMATED flag is asserted.
        flags: set[Flag] = set()

        return Relation(
            source=EntityId(source),
            target=EntityId(target),
            kind=RelationKind.TRADES_WITH,
            period=Period.annual(rec.year),
            value=rec.value_usd,
            unit=USD,
            commodity=(
                CommodityId(rec.commodity) if rec.commodity != "TOTAL" else None
            ),
            flags=frozenset(flags),
            released_at=self.released_at,
            reported_by=EntityId(reporter),
            provenance=Provenance(
                source=COMTRADE,
                source_series=f"{rec.flow_code}:{rec.commodity}",
                source_release=f"estimation_flag={rec.estimation_flag}",
                retrieved_at=resp.retrieved_at,
                request_fingerprint=fingerprint(str(COMTRADE), resp.endpoint, resp.params),
                raw_cache_ref=f"{COMTRADE}/{resp.fingerprint}",
                transformations=(
                    Transformation(
                        kind="flow_direction",
                        detail=(
                            f"{rec.flow_code} reported by {reporter}: "
                            f"stored as {source} -> {target}"
                        ),
                        applied_at=datetime.now(UTC),
                    ),
                ),
            ),
        )
