"""Harmonize raw World Bank records into canonical Observations.

This is where transformation happens, and where it gets recorded. Connectors
hand over verbatim payloads; everything done to them from here on is written
into `Provenance.transformations` so it can be replayed or audited.

See `docs/specs/data-sources.md` section 4 and ADR-0004.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, date, datetime

from ..registry.entities import EntityRegistry
from ..registry.indicators import IndicatorRegistry
from ..sources.cache import CachedResponse, fingerprint
from ..sources.worldbank import WORLDBANK, WBEntity, WBRecord
from ..types import (
    Entity,
    EntityId,
    EntityKind,
    Flag,
    IndicatorId,
    Observation,
    Period,
    Provenance,
    Transformation,
    Unit,
)


@dataclass
class HarmonizeStats:
    """What harmonization did and dropped.

    Reported rather than silently absorbed: a run that discards 40% of its
    records for want of an entity mapping should say so.
    """

    seen: int = 0
    emitted: int = 0
    null_value: int = 0
    unknown_entity: int = 0
    aggregate_entity: int = 0
    bad_period: int = 0

    def summary(self) -> str:
        return (
            f"{self.emitted}/{self.seen} observations emitted "
            f"(dropped: {self.null_value} null, {self.unknown_entity} unknown entity, "
            f"{self.aggregate_entity} aggregate, {self.bad_period} bad period)"
        )


def entities_from_worldbank(rows: list[WBEntity]) -> list[Entity]:
    """Convert World Bank entity rows to canonical entities.

    Aggregates are tagged rather than dropped: they are legitimate data, they
    just must never enter a cross-country panel by accident.
    """
    out: list[Entity] = []
    for r in rows:
        if len(r.iso3) != 3:
            continue
        out.append(
            Entity(
                id=EntityId(r.iso3),
                name=r.name,
                kind=EntityKind.AGGREGATE if r.is_aggregate else EntityKind.COUNTRY,
                iso2=r.iso2 or None,
                region=r.region or None,
                income_group=r.income_level or None,
            )
        )
    return out


class WorldBankHarmonizer:
    """Turns `WBRecord`s into `Observation`s with full provenance."""

    def __init__(
        self,
        entities: EntityRegistry,
        indicators: IndicatorRegistry,
        *,
        include_aggregates: bool = False,
    ) -> None:
        self.entities = entities
        self.indicators = indicators
        self.include_aggregates = include_aggregates
        self.stats = HarmonizeStats()

    def harmonize(
        self, records: Iterator[tuple[WBRecord, CachedResponse]]
    ) -> Iterator[Observation]:
        for rec, resp in records:
            self.stats.seen += 1
            obs = self._one(rec, resp)
            if obs is not None:
                self.stats.emitted += 1
                yield obs

    def _one(self, rec: WBRecord, resp: CachedResponse) -> Observation | None:
        # A null value is an absent measurement, not a zero. There is no
        # Observation for it -- see data-model.md section 1.
        if rec.value is None:
            self.stats.null_value += 1
            return None

        entity_id = self.entities.resolve(rec.country_iso3 or rec.country_name)
        if entity_id is None:
            self.stats.unknown_entity += 1
            return None

        entity = self.entities.get(entity_id)
        if entity is None:
            self.stats.unknown_entity += 1
            return None

        flags: set[Flag] = set()
        if entity.kind is EntityKind.AGGREGATE:
            if not self.include_aggregates:
                self.stats.aggregate_entity += 1
                return None
            flags.add(Flag.AGGREGATE_ENTITY)

        try:
            period = Period.annual(int(rec.date))
        except ValueError:
            self.stats.bad_period += 1
            return None

        if rec.obs_status:
            status = rec.obs_status.strip().upper()
            if status.startswith("E"):
                flags.add(Flag.ESTIMATED)
            elif status.startswith("P"):
                flags.add(Flag.PROVISIONAL)

        indicator_id = IndicatorId(rec.indicator)
        unit = self._unit_for(indicator_id)

        params = {**resp.params}
        prov = Provenance(
            source=WORLDBANK,
            source_series=rec.indicator,
            retrieved_at=resp.retrieved_at,
            request_fingerprint=fingerprint(str(WORLDBANK), resp.endpoint, params),
            raw_cache_ref=f"{WORLDBANK}/{resp.fingerprint}",
            source_release=rec.last_updated,
            transformations=(
                Transformation(
                    kind="entity_resolve",
                    detail=f"{rec.country_iso3 or rec.country_name!r} -> {entity_id}",
                    applied_at=datetime.now(UTC),
                ),
            ),
        )

        # WDI publishes one database-wide `lastupdated` date rather than a
        # per-observation release date. It is a coarse upper bound -- the value
        # was knowable by then, possibly earlier -- which makes it conservative
        # for backtesting and therefore safe to use. FRED/ALFRED will give true
        # per-observation vintages when that connector lands.
        released_at: date | None = None
        if rec.last_updated:
            try:
                released_at = date.fromisoformat(rec.last_updated)
            except ValueError:
                released_at = None

        return Observation(
            entity=entity_id,
            indicator=indicator_id,
            period=period,
            value=float(rec.value),
            unit=unit,
            provenance=prov,
            flags=frozenset(flags),
            released_at=released_at,
        )

    def _unit_for(self, indicator_id: IndicatorId) -> Unit:
        """The registry's unit where curated, else an explicitly unknown one.

        An uncurated indicator gets `dimension="unknown"`, which is what keeps
        it out of dimensional analysis rather than letting it pass a check it
        was never actually verified against.
        """
        ind = self.indicators.get(indicator_id)
        if ind is not None and ind.unit is not None:
            return ind.unit
        return Unit(dimension="unknown")
