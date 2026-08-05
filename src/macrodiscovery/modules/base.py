"""The analytical module contract.

The central abstraction of the framework. Symbolic regression is the first
module implementing it, not a privileged one -- causal discovery, network
analysis, Bayesian modelling, ABM, time-series analysis and literature
retrieval all plug in here.

The organising idea: **each module produces evidence that is synthesised,
rather than treated as definitive.** No module is authoritative. Synthesis
operates over a common `Evidence` type, so a claim supported by symbolic
regression, a causal graph and a network mechanism is visibly stronger than
one supported by curve fitting alone.

See `docs/specs/module-contract.md`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import Enum
from typing import Any

import pandas as pd

from ..types import EntityId, IndicatorId, Layer


class Direction(Enum):
    POSITIVE = "positive"
    NEGATIVE = "negative"
    NONMONOTONIC = "nonmonotonic"
    NONE = "none"


class Transform(Enum):
    """How a panel was transformed before fitting.

    Recorded because it changes what a relationship means: a result on levels
    and the same result on growth rates are different claims.
    """

    LEVELS = "levels"
    LOG = "log"
    DIFFERENCE = "difference"
    LOG_DIFFERENCE = "log_difference"
    WITHIN = "within"  # De-meaned by entity (fixed effects)


@dataclass(frozen=True, slots=True)
class Scope:
    """Where a claim applies. Never implicit."""

    entities: tuple[EntityId, ...]
    year_min: int
    year_max: int
    layers: frozenset[Layer] = frozenset()

    def describe(self) -> str:
        return f"{len(self.entities)} entities, {self.year_min}-{self.year_max}"


@dataclass(frozen=True, slots=True)
class RunProvenance:
    """What produced a piece of evidence, in enough detail to reproduce it."""

    module: str
    module_version: str
    dataset_version: str
    seed: int
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    backend: str | None = None


@dataclass(frozen=True, slots=True)
class Evidence:
    """One module's finding about a relationship.

    `support` is deliberately NOT a p-value and NOT comparable across modules.
    An R-squared and a conditional-independence test statistic are not on one
    scale, and forcing a common metric would manufacture false precision.
    Synthesis combines evidence by *agreement across independent methods*.
    """

    kind: str
    claim: str
    subject: tuple[IndicatorId, ...]
    support: float
    scope: Scope
    provenance: RunProvenance
    direction: Direction | None = None
    detail: Mapping[str, Any] = field(default_factory=dict)
    caveats: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not 0.0 <= self.support <= 1.0:
            raise ValueError(f"support must be in [0,1], got {self.support}")
        if not self.claim.strip():
            raise ValueError("evidence must carry a human-readable claim")


@dataclass(frozen=True, slots=True)
class DataRequirement:
    """What a module needs before it can run.

    Expressed as calibration targets as well as variable lists, because an
    agent-based model consumes targets rather than a fixed panel -- designing
    that in now avoids reshaping the interface later.
    """

    indicators: tuple[IndicatorId, ...]
    min_entities: int = 10
    min_periods: int = 10
    layers: frozenset[Layer] = frozenset()
    calibration_targets: tuple[IndicatorId, ...] = ()
    note: str = ""


@dataclass(frozen=True, slots=True)
class RunContext:
    """Everything a module needs besides the data.

    Determinism is a hard requirement: same slice + same context => same
    result. Every stochastic component takes its seed from here, or
    reproducibility claims are hollow and validation cannot distinguish a real
    effect from a lucky search.
    """

    seed: int = 0
    run_id: str = "adhoc"
    max_seconds: float | None = None
    max_evaluations: int | None = None
    extra: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class GraphSlice:
    """An immutable, self-describing extract handed to a module.

    Carries the indicator metadata rather than requiring a registry lookup, so
    dimensional analysis and identity filtering work on the slice alone. A
    module needs no ambient state and never reaches for the store itself.
    """

    panel: pd.DataFrame  # index (entity, year); columns = indicators
    indicators: Mapping[IndicatorId, Any]  # IndicatorId -> Indicator
    dataset_version: str
    scope: Scope
    dropped: Mapping[str, int] = field(default_factory=dict)
    # Point-in-time marker: when set, the slice admits only observations
    # published by this date (fail-closed). None = latest revisions.
    as_of: Any = None  # datetime.date | None

    @property
    def n_entities(self) -> int:
        return int(self.panel.index.get_level_values("entity").nunique())

    @property
    def n_periods(self) -> int:
        return int(self.panel.index.get_level_values("year").nunique())

    def caveats(self) -> list[str]:
        """Threats to any evidence derived from this slice.

        Propagated into `Evidence.caveats` so a result computed on twelve
        surviving countries says so in the report.
        """
        out: list[str] = []
        if self.n_entities < 30:
            out.append(
                f"only {self.n_entities} entities survived extraction; "
                f"results describe this subset, not economies in general"
            )
        for key, n in self.dropped.items():
            if n:
                out.append(f"extraction dropped {n} rows ({key})")
        if self.as_of is None:
            out.append(
                "fitted on latest-revision values; the figures published at "
                "the time may have differed (build an as_of slice for a "
                "real-time claim)"
            )
        else:
            out.append(
                f"point-in-time slice: only values published by {self.as_of}; "
                f"sources without release dates are excluded (fail-closed)"
            )
        return out


@dataclass
class ModuleResult:
    """What a module returns: evidence, plus what it had to say about itself."""

    module: str
    evidence: list[Evidence] = field(default_factory=list)
    searched_alternatives: int = 0
    seconds: float = 0.0
    notes: list[str] = field(default_factory=list)
    failed: str | None = None

    def summary(self) -> str:
        if self.failed:
            return f"{self.module}: FAILED {self.failed}"
        return (
            f"{self.module}: {len(self.evidence)} evidence items from "
            f"{self.searched_alternatives:,} candidates in {self.seconds:.1f}s"
        )


class AnalyticalModule(ABC):
    """A source of evidence about macroeconomic relationships."""

    name: str
    version: str
    evidence_kinds: frozenset[str]
    produces_indicators: bool = False  # True for network analysis (write-back)

    @abstractmethod
    def requirements(self, question: Any = None) -> DataRequirement:
        """Declare the slice this module needs, or decline the question."""

    @abstractmethod
    def run(self, data: GraphSlice, context: RunContext) -> ModuleResult:
        """Execute. Must be deterministic given the same slice, context, seed."""

    @abstractmethod
    def explain(self, evidence: Evidence) -> str:
        """Render evidence in prose a domain expert can evaluate.

        Mandatory, and it is the interpretability principle made enforceable:
        a module that cannot articulate its own output in reviewable terms
        does not belong in the framework.
        """


# --- candidates and hypotheses ----------------------------------------
# Evidence -> CandidateRelationship -> (validation) -> Hypothesis.
# The promotion path is one-directional and the gauntlet is not optional.


@dataclass(frozen=True, slots=True)
class CandidateRelationship:
    """A relationship proposed by one or more modules, not yet validated."""

    statement: str
    subject: tuple[IndicatorId, ...]
    evidence: tuple[Evidence, ...]
    scope: Scope
    searched_alternatives: int = 0

    @property
    def modules(self) -> tuple[str, ...]:
        return tuple(sorted({e.provenance.module for e in self.evidence}))


@dataclass(frozen=True, slots=True)
class Hypothesis:
    """A candidate that survived validation.

    Falsifiability is enforced at construction: a hypothesis without a stated
    refutation condition is not a scientific claim, and `searched_alternatives`
    travels with it permanently because a relationship selected from 10^6
    candidates and one selected from 10 are not comparable.
    """

    statement: str
    supporting: tuple[Evidence, ...]
    validation: Any  # ValidationRecord; typed loosely to avoid a cycle
    refutation_condition: str
    scope: Scope
    searched_alternatives: int = 0

    def __post_init__(self) -> None:
        if not self.refutation_condition.strip():
            raise ValueError(
                "A hypothesis without a stated refutation condition is not a "
                "scientific claim."
            )
        if self.validation is None:
            raise ValueError(
                "A hypothesis requires a ValidationRecord; candidates that have "
                "not faced the gauntlet are CandidateRelationships."
            )


# --- registry ----------------------------------------------------------

_REGISTRY: dict[str, type[AnalyticalModule]] = {}


def register(cls: type[AnalyticalModule]) -> type[AnalyticalModule]:
    """Register a module by name so orchestration can find it."""
    _REGISTRY[cls.name] = cls
    return cls


def get_module(name: str) -> type[AnalyticalModule]:
    if name not in _REGISTRY:
        raise KeyError(f"unknown module {name!r}; registered: {sorted(_REGISTRY)}")
    return _REGISTRY[name]


def registered() -> Sequence[str]:
    return sorted(_REGISTRY)
