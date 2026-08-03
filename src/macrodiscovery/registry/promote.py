"""Build a registry from source catalogs via assisted curation.

Promotion policy, per ADR-0006:

* The hand-curated seed always wins. It was written from the spec by a human
  and is the ground truth the proposer is validated against.
* HIGH-confidence proposals with a real dimension and a resolved layer are
  auto-promoted to CURATED.
* Everything else is ingested UNCURATED: stored, queryable, and usable in
  targeted analysis, but withheld from automated search.

The proposer is verified against the seed before it is trusted (see
`tests/test_curation.py`). That test is what earns auto-promotion the right to
skip human review, and it must keep passing.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from ..sources.base import SeriesDescriptor
from .curation import Proposal, propose
from .indicators import CURATED_SEED, IndicatorRegistry


@dataclass
class PromotionReport:
    """What promotion did, and why."""

    total: int = 0
    from_seed: int = 0
    auto_promoted: int = 0
    uncurated: int = 0
    by_layer: dict[str, int] | None = None

    def summary(self) -> str:
        curated = self.from_seed + self.auto_promoted
        return (
            f"{self.total} indicators: {curated} curated "
            f"({self.from_seed} hand-seeded, {self.auto_promoted} auto-promoted), "
            f"{self.uncurated} uncurated"
        )


def build_registry(
    descriptors: Iterable[SeriesDescriptor],
    *,
    auto_promote: bool = True,
) -> tuple[IndicatorRegistry, PromotionReport]:
    """Build an indicator registry from a source catalog."""
    registry = IndicatorRegistry(CURATED_SEED)
    seed_ids = {str(i.id) for i in CURATED_SEED}
    report = PromotionReport(from_seed=len(seed_ids), by_layer={})

    for d in descriptors:
        report.total += 1
        if d.native_id in seed_ids:
            continue  # Hand curation wins.

        p = propose(d.native_id, d.name, (d.extra or {}).get("topics") or [], d.description)
        curated = auto_promote and p.auto_promotable
        registry.add(p.to_indicator(curated=curated))

        if curated:
            report.auto_promoted += 1
            if p.layer:
                key = p.layer.name
                report.by_layer[key] = report.by_layer.get(key, 0) + 1
        else:
            report.uncurated += 1

    report.total += len(seed_ids)
    return registry, report


def review_queue(
    descriptors: Iterable[SeriesDescriptor], *, limit: int = 200
) -> list[Proposal]:
    """Proposals worth a curator's attention, best candidates first.

    These are the near-misses: a real unit and a resolved layer, blocked only
    by an unverified aggregation rule. Reviewing these is the cheapest way to
    grow the curated tier, which is why they are surfaced as a queue rather
    than left buried in the uncurated mass.
    """
    out: list[Proposal] = []
    seed_ids = {str(i.id) for i in CURATED_SEED}
    for d in descriptors:
        if d.native_id in seed_ids:
            continue
        p = propose(d.native_id, d.name, (d.extra or {}).get("topics") or [], d.description)
        if p.auto_promotable:
            continue
        if p.layer is not None and p.unit.unit.dimension not in {"unknown", "index"}:
            out.append(p)
        if len(out) >= limit:
            break
    return out
