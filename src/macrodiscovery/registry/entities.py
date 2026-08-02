"""Entity registry: countries, aggregates, and historical entities.

Countries are not stable. The USSR became fifteen states; Germany reunified;
Sudan split. A panel that silently treats "Germany" as one continuous series
across 1990 is lying about its data.

See `docs/specs/data-model.md` section 5.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from datetime import date
from pathlib import Path

from ..types import Entity, EntityId, EntityKind, Period

# Historical entities and discontinuities, with successor/predecessor links.
#
# Default policy is to BREAK the series at a discontinuity and flag it, rather
# than splice. Splicing is available as an explicit, provenance-recorded
# transformation -- but it must be a deliberate choice, because a spliced series
# that looks continuous will be treated as continuous.
HISTORICAL_ENTITIES: tuple[dict[str, object], ...] = (
    {
        "id": "SUN",
        "name": "USSR",
        "valid_to": "1991-12-26",
        "successors": [
            "ARM", "AZE", "BLR", "EST", "GEO", "KAZ", "KGZ", "LTU",
            "LVA", "MDA", "RUS", "TJK", "TKM", "UKR", "UZB",
        ],
    },
    {
        "id": "YUG",
        "name": "Yugoslavia",
        "valid_to": "1992-04-27",
        "successors": ["BIH", "HRV", "MKD", "MNE", "SRB", "SVN"],
    },
    {
        "id": "CSK",
        "name": "Czechoslovakia",
        "valid_to": "1992-12-31",
        "successors": ["CZE", "SVK"],
    },
    {
        "id": "DDR",
        "name": "German Democratic Republic",
        "valid_to": "1990-10-03",
        "successors": ["DEU"],
    },
    {
        "id": "SCG",
        "name": "Serbia and Montenegro",
        "valid_from": "1992-04-27",
        "valid_to": "2006-06-05",
        "predecessors": ["YUG"],
        "successors": ["SRB", "MNE"],
    },
)

# Entities whose territory or definition changed materially without the code
# changing. These are the dangerous ones: the series looks continuous.
DISCONTINUITIES: tuple[tuple[str, int, str], ...] = (
    ("DEU", 1990, "Reunification: pre-1990 data covers West Germany only"),
    ("SDN", 2011, "South Sudan secession: pre-2011 data includes South Sudan"),
    ("ETH", 1993, "Eritrean independence: pre-1993 data includes Eritrea"),
    ("YEM", 1990, "Unification of North and South Yemen"),
)


class EntityRegistry:
    """Resolves source-specific entity codes to canonical entities."""

    def __init__(self, entities: Iterable[Entity] = ()) -> None:
        self._by_id: dict[EntityId, Entity] = {}
        self._alias: dict[str, EntityId] = {}
        for e in entities:
            self.add(e)

    def add(self, entity: Entity) -> None:
        self._by_id[entity.id] = entity
        self._alias[entity.id.upper()] = entity.id
        if entity.iso2:
            self._alias[entity.iso2.upper()] = entity.id
        self._alias[entity.name.upper()] = entity.id

    def get(self, entity_id: str) -> Entity | None:
        canonical = self._alias.get(entity_id.strip().upper())
        return self._by_id.get(canonical) if canonical else None

    def resolve(self, code: str) -> EntityId | None:
        """Map a source code or name to a canonical entity id."""
        return self._alias.get(code.strip().upper())

    def countries(self) -> list[Entity]:
        """Real countries only -- aggregates excluded.

        This is the default population for cross-country analysis. Aggregates
        must be asked for explicitly.
        """
        return sorted(
            (e for e in self._by_id.values() if e.kind is EntityKind.COUNTRY),
            key=lambda e: e.id,
        )

    def aggregates(self) -> list[Entity]:
        return sorted(
            (e for e in self._by_id.values() if e.kind is EntityKind.AGGREGATE),
            key=lambda e: e.id,
        )

    def discontinuities(self, entity_id: str) -> list[tuple[int, str]]:
        """Known breaks for an entity, as (year, reason)."""
        return [(y, why) for eid, y, why in DISCONTINUITIES if eid == entity_id]

    def spans_discontinuity(self, entity_id: str, start: Period, end: Period) -> list[str]:
        """Reasons a period range crosses a known discontinuity.

        Used to attach caveats: a relationship fitted across German
        reunification is fitted across a definitional change in the entity.
        """
        return [
            f"{entity_id} {year}: {why}"
            for year, why in self.discontinuities(entity_id)
            if start.year < year <= end.year
        ]

    def __len__(self) -> int:
        return len(self._by_id)

    def __iter__(self) -> Iterator[Entity]:
        return iter(sorted(self._by_id.values(), key=lambda e: e.id))

    # -- persistence -------------------------------------------------------

    def save(self, path: Path | str) -> None:
        rows = [
            {
                "id": e.id,
                "name": e.name,
                "kind": e.kind.value,
                "iso2": e.iso2,
                "region": e.region,
                "income_group": e.income_group,
                "valid_from": e.valid_from.isoformat() if e.valid_from else None,
                "valid_to": e.valid_to.isoformat() if e.valid_to else None,
                "successors": list(e.successors),
                "predecessors": list(e.predecessors),
            }
            for e in self
        ]
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(rows, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path | str) -> EntityRegistry:
        rows = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            Entity(
                id=EntityId(r["id"]),
                name=r["name"],
                kind=EntityKind(r["kind"]),
                iso2=r.get("iso2"),
                region=r.get("region"),
                income_group=r.get("income_group"),
                valid_from=date.fromisoformat(r["valid_from"]) if r.get("valid_from") else None,
                valid_to=date.fromisoformat(r["valid_to"]) if r.get("valid_to") else None,
                successors=tuple(EntityId(s) for s in r.get("successors", ())),
                predecessors=tuple(EntityId(s) for s in r.get("predecessors", ())),
            )
            for r in rows
        )

    @classmethod
    def with_historical(cls, entities: Iterable[Entity] = ()) -> EntityRegistry:
        """Registry seeded with known historical entities."""
        reg = cls(entities)
        for h in HISTORICAL_ENTITIES:
            eid = EntityId(str(h["id"]))
            if reg.get(eid) is not None:
                continue
            vf = h.get("valid_from")
            vt = h.get("valid_to")
            reg.add(
                Entity(
                    id=eid,
                    name=str(h["name"]),
                    kind=EntityKind.HISTORICAL,
                    valid_from=date.fromisoformat(str(vf)) if vf else None,
                    valid_to=date.fromisoformat(str(vt)) if vt else None,
                    successors=tuple(EntityId(s) for s in h.get("successors", ())),  # type: ignore[union-attr]
                    predecessors=tuple(EntityId(s) for s in h.get("predecessors", ())),  # type: ignore[union-attr]
                )
            )
        return reg
