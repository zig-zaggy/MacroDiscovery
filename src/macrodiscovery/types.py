"""Core domain types.

Implements `docs/specs/data-model.md`. These types are the vocabulary the rest
of the framework speaks; they are deliberately frozen and validated at
construction, because an invalid observation that reaches storage is far more
expensive to find than one rejected at the boundary.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, datetime
from enum import Enum
from typing import NewType

EntityId = NewType("EntityId", str)
IndicatorId = NewType("IndicatorId", str)
SourceId = NewType("SourceId", str)


class Layer(Enum):
    """The ten domain layers. See `docs/ARCHITECTURE.md` section 2."""

    MONETARY = 1
    PRODUCTION = 2
    TRADE = 3
    COMPOSITION = 4
    PHYSICAL = 5
    ENVIRONMENT = 6
    HEALTH = 7
    INNOVATION = 8
    INSTITUTIONS = 9
    FINANCIAL = 10


class Frequency(Enum):
    ANNUAL = "A"
    QUARTERLY = "Q"
    MONTHLY = "M"
    WEEKLY = "W"
    DAILY = "D"


class Flag(Enum):
    """Source qualifications, preserved rather than discarded."""

    ESTIMATED = "estimated"
    PROVISIONAL = "provisional"
    IMPUTED = "imputed"
    BREAK_IN_SERIES = "break_in_series"
    AGGREGATE_ENTITY = "aggregate_entity"


class CurationTier(Enum):
    """See ADR-0006. Only CURATED indicators are eligible for automated search."""

    CURATED = "curated"
    UNCURATED = "uncurated"


class AggRule(Enum):
    """How a series aggregates across time. Never guessed -- see data-model.md section 2."""

    FLOW = "flow"
    STOCK_END = "stock_end"
    STOCK_AVG = "stock_avg"
    RATE_WEIGHTED = "rate_weighted"


class Stationarity(Enum):
    TYPICALLY_TRENDING = "trending"
    TYPICALLY_STATIONARY = "stationary"
    UNKNOWN = "unknown"


class UncertaintyKind(Enum):
    CONFIDENCE_95 = "confidence_95"
    CREDIBLE_95 = "credible_95"
    EXPERT_RANGE = "expert_range"


class EntityKind(Enum):
    COUNTRY = "country"
    AGGREGATE = "aggregate"
    HISTORICAL = "historical"


@dataclass(frozen=True, slots=True)
class Uncertainty:
    """An interval around a value.

    Present because for some sources the interval *is* the measurement: IHME
    health estimates and V-Dem's expert-coded indicators are not point
    observations, and recording them as such would misrepresent them.
    """

    lower: float
    upper: float
    kind: UncertaintyKind

    def __post_init__(self) -> None:
        if self.lower > self.upper:
            raise ValueError(f"uncertainty lower {self.lower} exceeds upper {self.upper}")


@dataclass(frozen=True, slots=True)
class Period:
    """A time period with explicit frequency.

    Frequency is explicit so that aggregation across frequencies is always a
    deliberate, rule-governed step rather than an implicit one.
    """

    year: int
    frequency: Frequency = Frequency.ANNUAL
    subperiod: int | None = None  # Quarter 1-4, month 1-12, week 1-53, day 1-366

    _LIMITS = {
        Frequency.QUARTERLY: 4,
        Frequency.MONTHLY: 12,
        Frequency.WEEKLY: 53,
        Frequency.DAILY: 366,
    }

    def __post_init__(self) -> None:
        if self.frequency is Frequency.ANNUAL:
            if self.subperiod is not None:
                raise ValueError("annual periods must not carry a subperiod")
        else:
            if self.subperiod is None:
                raise ValueError(f"{self.frequency.name} periods require a subperiod")
            limit = Period._LIMITS[self.frequency]
            if not 1 <= self.subperiod <= limit:
                raise ValueError(
                    f"subperiod {self.subperiod} out of range for {self.frequency.name}"
                )

    def __str__(self) -> str:
        if self.frequency is Frequency.ANNUAL:
            return str(self.year)
        if self.frequency is Frequency.DAILY:
            return self.to_date().isoformat()
        return f"{self.year}{self.frequency.value}{self.subperiod}"

    def to_date(self) -> date:
        """The period's start date, for ordering and vintage comparison."""
        from datetime import timedelta

        if self.frequency is Frequency.ANNUAL:
            return date(self.year, 1, 1)
        sub = self.subperiod or 1
        if self.frequency is Frequency.QUARTERLY:
            return date(self.year, 3 * (sub - 1) + 1, 1)
        if self.frequency is Frequency.MONTHLY:
            return date(self.year, sub, 1)
        if self.frequency is Frequency.WEEKLY:
            return date(self.year, 1, 1) + timedelta(weeks=sub - 1)
        return date(self.year, 1, 1) + timedelta(days=sub - 1)

    @classmethod
    def annual(cls, year: int) -> Period:
        return cls(year=year)

    @classmethod
    def from_date(cls, d: date, frequency: Frequency = Frequency.DAILY) -> Period:
        """Build a period containing the given date."""
        if frequency is Frequency.ANNUAL:
            return cls(d.year)
        if frequency is Frequency.QUARTERLY:
            return cls(d.year, frequency, (d.month - 1) // 3 + 1)
        if frequency is Frequency.MONTHLY:
            return cls(d.year, frequency, d.month)
        if frequency is Frequency.WEEKLY:
            return cls(d.year, frequency, (d.timetuple().tm_yday - 1) // 7 + 1)
        return cls(d.year, frequency, d.timetuple().tm_yday)

    @classmethod
    def daily(cls, d: date) -> Period:
        return cls.from_date(d, Frequency.DAILY)


@dataclass(frozen=True, slots=True)
class Unit:
    """A unit with explicit currency, scale, and basis.

    Mixing current and constant currency, or millions and billions, is the most
    common way a macro pipeline silently produces nonsense. Making every
    component explicit means such a mix is a type-level mismatch rather than a
    plausible-looking number.
    """

    dimension: str  # "currency", "ratio", "count", "energy/time", "mass", ...
    currency: str | None = None  # ISO-4217, e.g. "USD"
    scale: float = 1.0  # Multiplier to base units
    basis: str | None = None  # "current", "constant_2015", "ppp_2017"

    def __str__(self) -> str:
        bits = [self.dimension]
        if self.currency:
            bits.append(self.currency)
        if self.basis:
            bits.append(self.basis)
        if self.scale != 1.0:
            bits.append(f"x{self.scale:g}")
        return " ".join(bits)


@dataclass(frozen=True, slots=True)
class Transformation:
    """One harmonization step, recorded so it can be replayed or reversed."""

    kind: str  # "unit_scale", "entity_remap", "frequency_agg", ...
    detail: str  # Human-readable parameters
    applied_at: datetime


@dataclass(frozen=True, slots=True)
class Provenance:
    """Traces an observation back to a specific external request.

    The test of a provenance system is whether a skeptical reviewer can
    reconstruct any number from scratch. That requires the raw response
    (`raw_cache_ref`) plus every transformation applied to it, in order.
    """

    source: SourceId
    source_series: str
    retrieved_at: datetime
    request_fingerprint: str
    raw_cache_ref: str
    source_release: str | None = None
    transformations: tuple[Transformation, ...] = ()

    def with_transformation(self, t: Transformation) -> Provenance:
        """Return a copy with one more transformation recorded."""
        from dataclasses import replace

        return replace(self, transformations=(*self.transformations, t))


@dataclass(frozen=True, slots=True)
class Observation:
    """One measurement of one indicator for one entity at one time.

    There is no Observation with a null value: a gap in the data is the absence
    of a record. This forces every consumer to handle missingness deliberately
    rather than inheriting a silent NaN.
    """

    entity: EntityId
    indicator: IndicatorId
    period: Period
    value: float
    unit: Unit
    provenance: Provenance
    flags: frozenset[Flag] = frozenset()
    uncertainty: Uncertainty | None = None
    released_at: date | None = None

    def __post_init__(self) -> None:
        if self.value != self.value:  # NaN
            raise ValueError(
                "Observation value must not be NaN; a missing measurement is "
                "represented by the absence of an Observation."
            )

    def knowable_at(self, when: date) -> bool:
        """Whether this observation had been published by `when`.

        The basis of honest backtesting. A Q1 GDP estimate published in April
        must not reach a model forecasting in March -- and the failure mode if
        it does is silent: nothing errors, the model simply scores well on
        information it could not have had.

        An observation with no known release date is treated as NOT knowable.
        Failing closed matters here: assuming availability is exactly the
        optimistic error that produces flattering, wrong backtests.
        """
        return self.released_at is not None and self.released_at <= when


@dataclass(frozen=True, slots=True)
class Identity:
    """A definitional relationship between indicators.

    Recorded so the hypothesis engine can exclude candidates that are
    accounting identities. Rediscovering Y = C + I + G + NX with R^2 = 0.999
    looks like a triumph and is worth nothing.
    """

    expression: str  # e.g. "NY.GDP.MKTP.CD = NE.CON.TOTL.CD + NE.GDI.TOTL.CD + ..."
    components: tuple[IndicatorId, ...]
    note: str = ""


@dataclass(frozen=True, slots=True)
class Indicator:
    """Registry entry giving an indicator its semantics.

    The curated/uncurated split (ADR-0006) is what makes a wide data sweep safe:
    an indicator without a dimension cannot be dimensionally checked, so it is
    stored and queryable but withheld from automated search.
    """

    id: IndicatorId
    label: str
    layer: Layer
    curation: CurationTier = CurationTier.UNCURATED
    unit: Unit | None = None
    aggregation_rule: AggRule | None = None
    stationarity_prior: Stationarity = Stationarity.UNKNOWN
    identities: tuple[Identity, ...] = ()
    derived_from: tuple[IndicatorId, ...] = ()
    source_mappings: dict[SourceId, str] = field(default_factory=dict)
    description: str = ""

    def __post_init__(self) -> None:
        if self.curation is CurationTier.CURATED:
            missing = [
                name
                for name, val in (
                    ("unit", self.unit),
                    ("aggregation_rule", self.aggregation_rule),
                )
                if val is None
            ]
            if missing:
                raise ValueError(
                    f"curated indicator {self.id!r} is missing required metadata: "
                    f"{', '.join(missing)}. Either supply it or mark the indicator "
                    f"UNCURATED."
                )

    @property
    def searchable(self) -> bool:
        """Whether this indicator may enter automated symbolic-regression search."""
        return self.curation is CurationTier.CURATED


@dataclass(frozen=True, slots=True)
class Entity:
    """A country, aggregate, or historical entity.

    Aggregates are marked so they can be excluded from country-level analysis by
    default; World Bank responses mix them in with countries, and their silent
    inclusion is an easy way to contaminate a cross-country panel.
    """

    id: EntityId
    name: str
    kind: EntityKind
    iso2: str | None = None
    region: str | None = None
    income_group: str | None = None
    valid_from: date | None = None
    valid_to: date | None = None
    successors: tuple[EntityId, ...] = ()
    predecessors: tuple[EntityId, ...] = ()

    def __post_init__(self) -> None:
        if not re.fullmatch(r"[A-Z]{3}", self.id):
            raise ValueError(f"entity id {self.id!r} must be a 3-letter uppercase code")

    @property
    def is_country(self) -> bool:
        return self.kind is EntityKind.COUNTRY

    def existed_during(self, period: Period) -> bool:
        """Whether this entity existed during the given period."""
        if self.valid_from and period.year < self.valid_from.year:
            return False
        if self.valid_to and period.year > self.valid_to.year:
            return False
        return True
