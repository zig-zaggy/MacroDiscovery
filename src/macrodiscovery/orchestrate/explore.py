"""Exploratory discovery: the unattended sweep.

The README's first mode, made real: no question needed. Pick targets from the
data itself (by coverage, not by anyone's hunch), assemble a cross-layer
candidate pool for each, search functional forms, and put every Pareto-front
candidate through the full validation framework -- alternative measurements
included wherever the concept registry knows one. What comes out is a report
of survivors with their complete context, near misses with the test that
stopped them, and refutations with the reason.

Design decisions, stated because a sweep's honesty lives in them:

* **Targets are chosen by coverage, not interest.** The sweep ranks curated
  indicators by how many countries carry them in the window and walks down
  the list. A hand-picked target list would quietly become a hypothesis about
  where relationships live.
* **Candidate pools are cross-layer.** A target's candidates come from OTHER
  domain layers (plus the derived network indicators), which starves the
  search of near-tautologies -- the within-layer accounting identities the
  identity filter exists to catch -- and biases the sweep toward the
  interesting kind of relationship.
* **The target's own history is always in the pool.** Every search includes
  the target's first lag, so any survivor has, at minimum, beaten a search
  that could see an autoregressive term.
* **Every result is recorded**, not only survivors: the count of candidates
  refuted, and by which test, is the multiple-comparisons context a reader
  needs to interpret whatever did survive.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ..graph.slice import SliceError, build_slice
from ..graph.store import ObservationStore
from ..modules.base import CandidateRelationship, RunContext, Transform
from ..modules.symbolic import EngineConfig, HypothesisEngine
from ..registry.concepts import swap_map
from ..registry.indicators import IndicatorRegistry
from ..types import Indicator, IndicatorId, Layer, Stationarity
from ..validation.gauntlet import (
    Outcome,
    ValidationRecord,
    promote,
    refutation_for,
    run_gauntlet,
)

VERSION = "0.1.0"


@dataclass(frozen=True, slots=True)
class SweepConfig:
    """What a sweep may look at, and how hard."""

    layers: tuple[Layer, ...] = ()      # Empty = every layer
    start: int = 2000
    end: int = 2022
    # "levels" fits series as stored; "growth" transforms each variable by
    # its own metadata (see growth_transforms) so the search runs where the
    # levels sweep showed nothing lives: the changes, not the stocks.
    mode: str = "levels"
    max_targets: int = 8
    max_candidates: int = 6             # Pool size per target, by coverage
    min_entities: int = 60              # Floor for an indicator to participate
    # An indicator observed in too few years drags every joint dropna down
    # with it, and the out-of-time holdout becomes inconclusive by
    # construction - which, combined with a failed country holdout, used to
    # slip candidates through. Participants need real history.
    min_years: int = 15
    min_coverage: float = 0.5           # Slice completeness per entity
    # Targets must actually MOVE: median within-entity year-over-year
    # variation below this floor marks a near-constant (land area, slow
    # demographic stocks) whose only discoverable structure is persistence.
    min_variation: float = 0.01
    backend: str = "auto"
    permutations: int = 200
    include_target_lag: bool = True
    seed: int = 0


@dataclass
class SweepFinding:
    """One candidate's fate, with everything needed to interpret it."""

    target: str
    expression: str
    r2_in_sample: float
    outcome: str                        # "survived" | "near_miss" | "refuted"
    diagnosis: str
    fatal: str | None
    searched: int
    n_entities: int
    tests: dict[str, dict[str, Any]]
    refutation_condition: str | None = None

    @classmethod
    def from_record(
        cls, target: str, expression: str, r2: float, n_entities: int,
        record: ValidationRecord, refutation: str | None,
    ) -> SweepFinding:
        fatal = record.fatal_failure
        if fatal is None:
            outcome = "survived"
        else:
            # A near miss failed EXACTLY one fatal condition while clearing
            # the permutation floor -- the candidates a researcher might
            # rescue with a better variable, as opposed to noise.
            perm = record.results.get("permutation")
            perm_ok = perm is not None and perm.outcome is Outcome.PASSED
            outcome = "near_miss" if perm_ok else "refuted"
        return cls(
            target=target,
            expression=expression,
            r2_in_sample=r2,
            outcome=outcome,
            diagnosis=record.diagnosis(),
            fatal=fatal,
            searched=record.candidate.searched_alternatives,
            n_entities=n_entities,
            tests={
                name: {
                    "outcome": res.outcome.value,
                    "metric": res.metric,
                    "baseline": res.baseline,
                    "summary": res.summary,
                }
                for name, res in record.results.items()
            },
            refutation_condition=refutation,
        )


@dataclass
class SweepReport:
    config: SweepConfig
    dataset_version: str = ""
    started_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    seconds: float = 0.0
    targets_examined: list[str] = field(default_factory=list)
    targets_skipped: dict[str, str] = field(default_factory=dict)
    findings: list[SweepFinding] = field(default_factory=list)

    @property
    def survivors(self) -> list[SweepFinding]:
        return [f for f in self.findings if f.outcome == "survived"]

    @property
    def near_misses(self) -> list[SweepFinding]:
        return [f for f in self.findings if f.outcome == "near_miss"]

    def summary(self) -> str:
        n = len(self.findings)
        return (
            f"{len(self.targets_examined)} targets searched, {n} candidates "
            f"validated: {len(self.survivors)} survived, "
            f"{len(self.near_misses)} near misses, "
            f"{n - len(self.survivors) - len(self.near_misses)} refuted"
        )

    def to_json(self) -> dict[str, Any]:
        return {
            "sweep_version": VERSION,
            "dataset_version": self.dataset_version,
            "started_at": self.started_at.isoformat(),
            "seconds": round(self.seconds, 1),
            "config": {
                "layers": [layer.name for layer in self.config.layers],
                "mode": self.config.mode,
                "start": self.config.start,
                "end": self.config.end,
                "max_targets": self.config.max_targets,
                "max_candidates": self.config.max_candidates,
                "backend": self.config.backend,
                "permutations": self.config.permutations,
                "include_target_lag": self.config.include_target_lag,
                "seed": self.config.seed,
            },
            "summary": self.summary(),
            "targets_examined": self.targets_examined,
            "targets_skipped": self.targets_skipped,
            "findings": [f.__dict__ for f in self.findings],
        }

    def save(self, directory: Path | str) -> Path:
        out = Path(directory)
        out.mkdir(parents=True, exist_ok=True)
        stamp = self.started_at.strftime("%Y%m%dT%H%M%SZ")
        path = out / f"sweep-{stamp}-seed{self.config.seed}.json"
        path.write_text(
            json.dumps(self.to_json(), indent=2, default=str), encoding="utf-8"
        )
        return path


# Unit dimensions whose values are positive magnitudes, where a growth rate
# (log-difference) is meaningful. Ratios, indexes and rates fall back to
# plain differences: they can be zero or negative, and log of either is a
# dropped row pretending to be a transformation.
_LOGGABLE_DIMENSIONS = {
    "count", "currency", "energy", "mass", "area",
    "count/person", "currency/person", "energy/person", "mass/person",
}


def growth_transforms(
    indicators: dict[str, Indicator | None],
    measured_trend: dict[str, float] | None = None,
) -> dict[str, Transform]:
    """Per-variable transforms for growth mode: measurement first, label second.

    The levels sweep's verdict was that persistence dominates stocks; the
    economically interesting structure lives in changes. But "take growth of
    everything" would mangle the variables that are ALREADY rates -- the
    growth of an unemployment rate is a strange object. So:

    * a variable whose MEASURED trend is strong (median |rank corr with
      year| >= 0.8) is transformed as trending regardless of its label --
      the first growth sweep ran adult mortality in levels because a label
      called it stationary while it fell for two decades everywhere, and
      hand-curated labels are deliberately beyond machine correction, so
      the decision reads the measurement instead;
    * otherwise the stationarity prior decides: typically-stationary stays
      in levels (it already is the change), anything else is trending;
    * trending magnitudes (GDP, population) -> log-difference, i.e. growth
      rates; trending ratios -> plain difference, since they can touch zero
      or run negative and log of either is a dropped row.
    """
    trend = measured_trend or {}
    out: dict[str, Transform] = {}
    for name, ind in indicators.items():
        measured = trend.get(name)
        clearly_trending = measured is not None and measured >= 0.8
        stationary_label = (
            ind is not None
            and ind.stationarity_prior is Stationarity.TYPICALLY_STATIONARY
        )
        if stationary_label and not clearly_trending:
            out[name] = Transform.LEVELS
        elif (
            ind is not None and ind.unit is not None
            and ind.unit.dimension in _LOGGABLE_DIMENSIONS
        ):
            out[name] = Transform.LOG_DIFFERENCE
        else:
            out[name] = Transform.DIFFERENCE
    return out


def rank_targets(
    coverage,  # pd.DataFrame from ObservationStore.coverage()
    registry: IndicatorRegistry,
    config: SweepConfig,
) -> list[str]:
    """Targets, by the data: best-covered curated indicators in the window.

    Selection is round-robin ACROSS layers, best-covered first within each:
    coverage alone favours whatever domain is measured most (four of six
    targets in the first sweep were demographic, because demographers count
    everyone), and a default sweep should survey the economy, not the
    census. One target per concept-ish prefix family (the first two id
    segments), so the budget is not spent on eight flavours of one
    aggregate.
    """
    searchable = {str(i.id): i for i in registry.searchable()}
    usable = coverage[
        coverage["indicator"].isin(searchable)
        & (coverage["entities"] >= config.min_entities)
        & (coverage["years"] >= config.min_years)
    ]
    if "variation" in usable.columns:
        usable = usable[usable["variation"] >= config.min_variation]
    if config.layers:
        wanted_layers = set(config.layers)
        usable = usable[usable["indicator"].map(
            lambda i: searchable[i].layer in wanted_layers
        )]
    ranked = usable.sort_values(["entities", "years"], ascending=False)

    # Queue per layer, already in coverage order. Dict insertion order means
    # layers take turns in the order of their best-covered representative.
    queues: dict[Layer, list[str]] = {}
    for ident in ranked["indicator"]:
        queues.setdefault(searchable[ident].layer, []).append(ident)

    out: list[str] = []
    families: set[str] = set()
    layer_cycle = list(queues)
    while len(out) < config.max_targets and any(queues.values()):
        for layer in layer_cycle:
            queue = queues.get(layer, [])
            while queue:
                ident = queue.pop(0)
                family = ".".join(ident.split(".")[:2])
                if family in families:
                    continue
                families.add(family)
                out.append(ident)
                break
            if len(out) >= config.max_targets:
                break
    return out


def candidate_pool(
    target: str,
    coverage,  # pd.DataFrame
    registry: IndicatorRegistry,
    config: SweepConfig,
) -> list[str]:
    """Cross-layer candidates for one target, by coverage."""
    searchable = {str(i.id): i for i in registry.searchable()}
    target_layer = searchable[target].layer if target in searchable else None
    usable = coverage[
        coverage["indicator"].isin(searchable)
        & (coverage["entities"] >= config.min_entities)
        & (coverage["years"] >= config.min_years)
        & (coverage["indicator"] != target)
    ]
    cross = usable[usable["indicator"].map(
        lambda i: searchable[i].layer is not target_layer
    )]
    ranked = cross.sort_values(["entities", "years"], ascending=False)

    out: list[str] = []
    families = {".".join(target.split(".")[:2])}
    for ident in ranked["indicator"]:
        family = ".".join(ident.split(".")[:2])
        if family in families:
            continue
        families.add(family)
        out.append(ident)
        if len(out) >= config.max_candidates:
            break
    return out


def explore(
    store: ObservationStore,
    registry: IndicatorRegistry,
    config: SweepConfig | None = None,
    *,
    progress: Any = None,  # Callable[[str], None] | None
) -> SweepReport:
    """Run the sweep. Deterministic for a given store state, config and seed."""
    config = config or SweepConfig()
    say = progress or (lambda _msg: None)
    started = time.monotonic()
    report = SweepReport(config=config, dataset_version=store.dataset_version())

    say("Scanning coverage and variation ...")
    coverage = store.coverage(
        start=config.start, end=config.end, with_variation=True
    )
    targets = rank_targets(coverage, registry, config)
    say(f"  {len(targets)} targets selected by coverage "
        f"(variation floor {config.min_variation})")

    for target in targets:
        pool = candidate_pool(target, coverage, registry, config)
        if not pool:
            report.targets_skipped[target] = "no cross-layer candidates"
            continue

        swaps = swap_map((target, *pool))
        try:
            sl = build_slice(
                store, registry,
                [target, *pool, *[s for s in swaps.values() if s not in pool]],
                start=config.start, end=config.end,
                min_coverage=config.min_coverage,
            )
        except SliceError as exc:
            report.targets_skipped[target] = str(exc)[:120]
            continue

        lags = {target: (1,)} if config.include_target_lag else {}
        variable_transforms: dict[str, Transform] = {}
        if config.mode == "growth":
            trend_map = (
                dict(zip(coverage["indicator"], coverage["trend"]))
                if "trend" in coverage.columns else {}
            )
            variable_transforms = growth_transforms(
                {name: registry.get(name) for name in (target, *pool)},
                measured_trend=trend_map,
            )
        engine = HypothesisEngine(EngineConfig(
            target=IndicatorId(target),
            candidates=tuple(IndicatorId(c) for c in pool),
            backend=config.backend,
            variable_transforms=variable_transforms,
            lags=lags,
        ))
        result = engine.run(sl, RunContext(seed=config.seed))
        if result.failed or not result.evidence:
            report.targets_skipped[target] = result.failed or "empty Pareto front"
            continue

        report.targets_examined.append(target)
        say(f"  {target}: {len(result.evidence)} candidates from "
            f"{result.searched_alternatives:,} searched")

        for ev in result.evidence:
            candidate = CandidateRelationship(
                ev.claim, ev.subject, (ev,), ev.scope,
                result.searched_alternatives,
            )
            record = run_gauntlet(
                candidate, sl,
                seed=config.seed,
                permutations=config.permutations,
                alternatives=swaps or None,
            )
            hypothesis = promote(candidate, record, refutation_for(ev))
            report.findings.append(SweepFinding.from_record(
                target=target,
                expression=str(ev.detail.get("expression")),
                r2=float(ev.detail.get("r2_in_sample", float("nan"))),
                n_entities=sl.n_entities,
                record=record,
                refutation=(hypothesis.refutation_condition if hypothesis else None),
            ))

    report.seconds = time.monotonic() - started
    return report


def render(report: SweepReport) -> str:
    """The report as terminal-readable text."""
    lines = [
        f"Exploratory sweep - {report.summary()}",
        f"Window {report.config.start}-{report.config.end} · mode "
        f"{report.config.mode} · backend {report.config.backend} · seed "
        f"{report.config.seed} · dataset {report.dataset_version} · "
        f"{report.seconds:.0f}s",
        "",
    ]
    if report.survivors:
        lines.append("SURVIVED the validation framework:")
        for f in report.survivors:
            lines.append(
                f"  {f.target} ~ {f.expression}"
            )
            lines.append(
                f"      R2={f.r2_in_sample:.3f} in-sample · {f.n_entities} "
                f"countries · {f.searched:,} candidates searched"
            )
            for name in ("permutation", "out_of_country", "out_of_time",
                         "benchmark", "bootstrap", "alternative_source"):
                t = f.tests.get(name)
                if t:
                    lines.append(f"      {name:20} {t['outcome']:13} {t['summary']}")
            lines.append("")
    if report.near_misses:
        lines.append("NEAR MISSES (failed one fatal test, cleared the noise floor):")
        for f in report.near_misses:
            lines.append(f"  {f.target} ~ {f.expression}")
            lines.append(f"      {f.fatal}")
        lines.append("")
    refuted = [f for f in report.findings if f.outcome == "refuted"]
    if refuted:
        lines.append(f"REFUTED: {len(refuted)} candidates "
                     f"(the multiple-comparisons context for the above)")
    if report.targets_skipped:
        lines.append("")
        lines.append("Skipped targets:")
        for tgt, why in report.targets_skipped.items():
            lines.append(f"  {tgt}: {why}")
    return "\n".join(lines)
