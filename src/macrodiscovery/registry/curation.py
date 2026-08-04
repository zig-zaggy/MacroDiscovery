"""Assisted curation: propose indicator metadata, never assume it.

ADR-0006 rejected auto-inferring metadata, because a subtly wrong dimension is
worse than an absent one -- it produces confident filtering that is wrong. This
module does not overturn that. It *proposes* metadata and records how confident
the proposal is; promotion to CURATED still requires the proposal to be either
high-confidence-and-verifiable or human-reviewed.

The World Bank's own `unit` field is empty on all 29,544 indicators, so the
only machine-readable signal is the trailing parenthetical in the indicator
name ("GDP (current US$)"). That convention holds for ~73% of indicators and is
regular enough to parse, but it is a naming convention rather than a data
contract, which is exactly why output here is a proposal.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum

from ..types import AggRule, Indicator, Layer, Stationarity, Unit


class Confidence(Enum):
    """How much trust a proposal has earned.

    HIGH proposals may be auto-promoted; MEDIUM and LOW require review. The
    split exists so that breadth does not silently buy itself wrong semantics.
    """

    HIGH = "high"  # Unambiguous pattern, verified against a known form
    MEDIUM = "medium"  # Clear pattern, but the dimension needs a human eye
    LOW = "low"  # Guess; recorded for a curator to accept or reject
    NONE = "none"  # No parseable signal


@dataclass(frozen=True, slots=True)
class UnitProposal:
    unit: Unit
    confidence: Confidence
    evidence: str  # The substring the proposal was derived from
    note: str = ""


# Unit patterns, most specific first. Each maps a name parenthetical to a Unit
# plus the confidence that mapping deserves.
_PATTERNS: tuple[tuple[str, Unit, Confidence], ...] = (
    # --- currency, with basis ------------------------------------------
    (r"^current US\$$", Unit("currency", "USD", 1.0, "current"), Confidence.HIGH),
    (r"^constant (\d{4}) US\$$", Unit("currency", "USD", 1.0, "constant"), Confidence.HIGH),
    (r"^current LCU$", Unit("currency", None, 1.0, "current"), Confidence.HIGH),
    (r"^constant LCU$", Unit("currency", None, 1.0, "constant"), Confidence.HIGH),
    (r"^constant (\d{4}) international \$$",
     Unit("currency", "USD", 1.0, "ppp"), Confidence.HIGH),
    (r"^current international \$$", Unit("currency", "USD", 1.0, "ppp"), Confidence.HIGH),
    (r"^USD million$", Unit("currency", "USD", 1e6, "current"), Confidence.HIGH),
    (r"^USD billion$", Unit("currency", "USD", 1e9, "current"), Confidence.HIGH),
    (r"^US\$$", Unit("currency", "USD", 1.0, "current"), Confidence.MEDIUM),
    # External-debt series prefix the concept onto the unit: "DOD, current US$"
    # (debt outstanding), "TDS" (total debt service), "INT" (interest), and so
    # on. The unit itself is unambiguous; only the concept varies.
    (r"^[A-Z]{2,4}, current US\$$", Unit("currency", "USD", 1.0, "current"), Confidence.HIGH),
    (r"^[A-Z]{2,4}, current LCU$", Unit("currency", None, 1.0, "current"), Confidence.HIGH),
    (r"^BoP, current US\$$", Unit("currency", "USD", 1.0, "current"), Confidence.HIGH),
    (r"^real chained (\d{4}) US\$$",
     Unit("currency", "USD", 1.0, "constant"), Confidence.HIGH),
    (r"^constant (\d{4}) US\$, millions$",
     Unit("currency", "USD", 1e6, "constant"), Confidence.HIGH),
    # --- ratios and percentages ----------------------------------------
    (r"^%$", Unit("ratio", None, 0.01), Confidence.HIGH),
    (r"^% of GDP$", Unit("ratio", None, 0.01), Confidence.HIGH),
    (r"^annual %$", Unit("ratio", None, 0.01), Confidence.HIGH),
    (r"^annual % growth$", Unit("ratio", None, 0.01), Confidence.HIGH),
    (r"^% of\b.*", Unit("ratio", None, 0.01), Confidence.HIGH),
    # Age- and cohort-restricted percentages: "% age 15+", "% ages 15-24".
    # The population base differs but the unit does not.
    (r"^% ages? [\d+\-,\s]+$", Unit("ratio", None, 0.01), Confidence.HIGH),
    (r"^%\s*\(.*\)$", Unit("ratio", None, 0.01), Confidence.MEDIUM),
    (r"^% .*", Unit("ratio", None, 0.01), Confidence.MEDIUM),
    (r"^per 1,000\b.*", Unit("ratio", None, 1e-3), Confidence.HIGH),
    (r"^per 100,000\b.*", Unit("ratio", None, 1e-5), Confidence.HIGH),
    (r"^per capita$", Unit("ratio/person"), Confidence.MEDIUM),
    # --- physical ------------------------------------------------------
    (r"^GWh$", Unit("energy", None, 3.6e12), Confidence.HIGH),  # -> joules
    (r"^kWh$", Unit("energy", None, 3.6e6), Confidence.HIGH),
    (r"^kt$", Unit("mass", None, 1e6), Confidence.HIGH),  # -> kg
    (r"^Mt.*", Unit("mass", None, 1e9), Confidence.HIGH),
    # "kg of oil equivalent" is an ENERGY measure expressed as a mass proxy.
    # Treating it as mass would let dimensional analysis reject valid
    # energy-intensity candidates. 1 kgoe = 41.868 MJ.
    (r"^kg of oil equivalent per capita$",
     Unit("energy/person", None, 4.1868e7), Confidence.HIGH),
    (r"^kg of oil equivalent.*", Unit("energy", None, 4.1868e7), Confidence.HIGH),
    (r"^kg per capita.*", Unit("mass/person", None, 1.0), Confidence.HIGH),
    (r"^kg.*", Unit("mass", None, 1.0), Confidence.HIGH),
    (r"^metric tons per capita.*", Unit("mass/person", None, 1e3), Confidence.HIGH),
    (r"^metric tons.*", Unit("mass", None, 1e3), Confidence.HIGH),
    (r"^t CO2e per capita$", Unit("mass/person", None, 1e3), Confidence.HIGH),
    (r"^sq\.? km$", Unit("area", None, 1e6), Confidence.HIGH),  # -> m^2
    (r"^hectares?$", Unit("area", None, 1e4), Confidence.HIGH),
    # --- counts and time -----------------------------------------------
    (r"^number$", Unit("count"), Confidence.MEDIUM),
    (r"^total$", Unit("count"), Confidence.LOW),
    (r"^years?$", Unit("time"), Confidence.HIGH),
    (r"^days?$", Unit("time", None, 1 / 365.25), Confidence.HIGH),
    # --- explicitly not units ------------------------------------------
    (r"^mean score$", Unit("index"), Confidence.MEDIUM),
    (r"^(scale|index|Class|Category)\b.*", Unit("index"), Confidence.LOW),
    (r"^1=.*|^yes=1.*", Unit("index"), Confidence.LOW),
)

_COMPILED = tuple((re.compile(p, re.I), u, c) for p, u, c in _PATTERNS)

_TRAILING_PAREN = re.compile(r"\(([^()]*)\)\s*$")

# Topic -> layer. The World Bank's own topic tags are a reasonable first
# assignment, but they are coarse and cross-cutting, so layer assignment is
# treated as a proposal like everything else here.
_TOPIC_LAYER: dict[str, Layer] = {
    "Economy & Growth": Layer.MONETARY,
    "Financial Sector": Layer.FINANCIAL,
    "Private Sector": Layer.PRODUCTION,
    "Labor & Social Protection": Layer.PRODUCTION,
    "Trade": Layer.TRADE,
    "External Debt": Layer.FINANCIAL,
    "Energy & Mining": Layer.PHYSICAL,
    "Agriculture & Rural Development": Layer.PHYSICAL,
    "Infrastructure": Layer.PHYSICAL,
    "Environment": Layer.ENVIRONMENT,
    "Climate Change": Layer.ENVIRONMENT,
    "Health": Layer.HEALTH,
    "Science & Technology": Layer.INNOVATION,
    "Education": Layer.INSTITUTIONS,
    "Public Sector": Layer.INSTITUTIONS,
    "Gender": Layer.COMPOSITION,
    "Social Development": Layer.COMPOSITION,
    "Urban Development": Layer.COMPOSITION,
    "Poverty": Layer.COMPOSITION,
    "Aid Effectiveness": Layer.INSTITUTIONS,
}


def parse_unit(name: str) -> UnitProposal:
    """Propose a unit from an indicator name's trailing parenthetical."""
    m = _TRAILING_PAREN.search(name or "")
    if not m:
        return UnitProposal(Unit("unknown"), Confidence.NONE, "", "no trailing parenthetical")

    text = m.group(1).strip()
    for pattern, unit, conf in _COMPILED:
        hit = pattern.match(text)
        if hit:
            # Capture a constant-price base year where the pattern exposed one.
            if unit.basis in {"constant", "ppp"} and hit.groups():
                year = hit.group(1)
                unit = Unit(unit.dimension, unit.currency, unit.scale, f"{unit.basis}_{year}")
            # "per capita" and "per person" are intensive: the dimension is
            # per-person, and conflating that with the extensive total would
            # let dimensional analysis pass equations that mix the two.
            lowered = (name or "").lower()
            if (
                ("per capita" in lowered or "per person" in lowered)
                and "/" not in unit.dimension
                and unit.dimension not in {"unknown", "index"}
            ):
                unit = Unit(f"{unit.dimension}/person", unit.currency, unit.scale, unit.basis)
            return UnitProposal(unit, conf, text)

    return UnitProposal(Unit("unknown"), Confidence.NONE, text, "no pattern matched")


# World Bank indicator IDs are systematically prefixed by subject area, and
# that prefix is far better layer evidence than the topic tags: 81% of
# indicators carry no topics at all, while nearly all follow the ID convention.
_PREFIX_LAYER: tuple[tuple[str, Layer], ...] = (
    # Order matters -- longer, more specific prefixes first.
    ("NY.GDP", Layer.MONETARY),
    ("NY.GNP", Layer.MONETARY),
    ("NY.GNS", Layer.PRODUCTION),
    ("NY.ADJ", Layer.ENVIRONMENT),  # Adjusted savings: resource depletion
    ("NE.CON", Layer.PRODUCTION),
    ("NE.GDI", Layer.PRODUCTION),
    ("NE.EXP", Layer.TRADE),
    ("NE.IMP", Layer.TRADE),
    ("NE.TRD", Layer.TRADE),
    ("NE.RSB", Layer.TRADE),
    ("NV.", Layer.COMPOSITION),  # Value added by sector
    ("TX.", Layer.TRADE),  # Exports
    ("TM.", Layer.TRADE),  # Imports
    ("TT.", Layer.TRADE),
    ("BX.", Layer.FINANCIAL),  # BoP credits
    ("BM.", Layer.FINANCIAL),  # BoP debits
    ("BN.", Layer.FINANCIAL),  # BoP net
    ("DT.", Layer.FINANCIAL),  # External debt
    ("FD.", Layer.FINANCIAL),
    ("FS.", Layer.FINANCIAL),
    ("CM.", Layer.FINANCIAL),
    ("FB.", Layer.FINANCIAL),
    ("CC.", Layer.FINANCIAL),
    ("FM.", Layer.MONETARY),  # Money supply
    ("FP.", Layer.MONETARY),  # Prices
    ("FR.", Layer.MONETARY),  # Interest rates
    ("PA.", Layer.MONETARY),  # Exchange rates / PPP
    ("PX.", Layer.MONETARY),
    ("GC.", Layer.MONETARY),  # Government finance
    ("GB.", Layer.INNOVATION),  # R&D
    ("IP.", Layer.INNOVATION),  # Patents / IP
    ("IT.", Layer.INNOVATION),  # ICT
    ("TX.VAL.TECH", Layer.INNOVATION),
    ("SL.", Layer.PRODUCTION),  # Labour
    ("SP.POP", Layer.COMPOSITION),
    ("SP.DYN", Layer.HEALTH),  # Fertility, mortality, life expectancy
    ("SP.URB", Layer.COMPOSITION),
    ("SP.RUR", Layer.COMPOSITION),
    ("SP.", Layer.COMPOSITION),
    ("SH.", Layer.HEALTH),
    ("SE.", Layer.INSTITUTIONS),  # Education
    ("SI.", Layer.COMPOSITION),  # Income distribution / poverty
    ("SG.", Layer.COMPOSITION),  # Gender
    ("SN.", Layer.HEALTH),  # Nutrition
    ("VC.", Layer.INSTITUTIONS),  # Conflict / fragility
    ("IQ.", Layer.INSTITUTIONS),  # Institutional quality
    ("GE.", Layer.INSTITUTIONS),
    ("RL.", Layer.INSTITUTIONS),
    ("RQ.", Layer.INSTITUTIONS),
    ("CC.EST", Layer.INSTITUTIONS),
    ("PV.", Layer.INSTITUTIONS),
    ("VA.", Layer.INSTITUTIONS),
    ("IC.", Layer.INSTITUTIONS),  # Business environment
    ("EG.", Layer.PHYSICAL),  # Energy
    ("EN.GHG", Layer.ENVIRONMENT),
    ("EN.ATM", Layer.ENVIRONMENT),
    ("EN.CO2", Layer.ENVIRONMENT),
    ("EN.CLC", Layer.ENVIRONMENT),
    ("EN.MAM", Layer.ENVIRONMENT),
    ("EN.BIR", Layer.ENVIRONMENT),
    ("EN.FSH", Layer.ENVIRONMENT),
    ("EN.HPT", Layer.ENVIRONMENT),
    ("EN.POP", Layer.COMPOSITION),
    ("EN.URB", Layer.COMPOSITION),
    ("EN.", Layer.ENVIRONMENT),
    ("ER.", Layer.ENVIRONMENT),  # Protected areas, resources
    ("AG.LND.FRST", Layer.ENVIRONMENT),
    ("AG.", Layer.PHYSICAL),  # Agriculture
    ("IS.", Layer.PHYSICAL),  # Infrastructure / transport
    ("MS.", Layer.INSTITUTIONS),  # Military
    ("DC.", Layer.INSTITUTIONS),  # Aid
    ("BG.", Layer.TRADE),
    ("LP.", Layer.TRADE),  # Logistics performance
)


def propose_layer(
    topics: list[str | None], indicator_id: str = ""
) -> tuple[Layer | None, Confidence]:
    """Propose a domain layer from the indicator ID prefix, then topic tags.

    The ID prefix is tried first because it is far better evidence: 81% of WDI
    indicators carry no topic tags, while nearly all follow the documented ID
    convention. Topics remain a fallback for non-conforming IDs.
    """
    ident = (indicator_id or "").upper()
    for prefix, layer in _PREFIX_LAYER:
        if ident.startswith(prefix):
            return layer, Confidence.HIGH

    named = [t.strip() for t in topics if t and t.strip()]
    for t in named:
        layer = _TOPIC_LAYER.get(t)
        if layer is not None:
            # Multiple topics means the assignment is genuinely ambiguous --
            # many indicators are tagged across cross-cutting themes.
            conf = Confidence.MEDIUM if len(named) > 1 else Confidence.HIGH
            return layer, conf
    return None, Confidence.NONE


# Indicator-ID markers that settle flow-vs-stock. Getting this wrong is
# invisible in the output -- summing a stock or averaging a flow yields a
# plausible number -- so only unambiguous markers earn HIGH.
_STOCK_MARKERS: tuple[str, ...] = (
    "DT.DOD",  # Debt outstanding and disbursed
    "FI.RES",  # Reserves
    "SP.POP",  # Population
    "SL.TLF",  # Labour force
    "AG.LND",  # Land area
    "CM.MKT.LCAP",  # Market capitalisation
    "IC.BUS.NDNS",  # Business density
)
_FLOW_MARKERS: tuple[str, ...] = (
    "NY.GDP.MKTP",
    "NY.GNP",
    "NE.CON",
    "NE.GDI",
    "NE.EXP",
    "NE.IMP",
    "TX.VAL",
    "TM.VAL",
    "DT.DIS",  # Disbursements
    "DT.TDS",  # Debt service
    "DT.INT",  # Interest payments
    "BX.KLT",
    "BM.KLT",
    "GB.XPD",
    "SE.XPD",
    "MS.MIL.XPND",
)


def propose_aggregation(
    name: str, unit: Unit, indicator_id: str = ""
) -> tuple[AggRule, Confidence]:
    """Propose how a series aggregates across time.

    Both the ID convention and the name are used. The ID is the stronger
    signal, so an explicit marker earns HIGH; a name-only inference stays at
    MEDIUM and therefore out of the curated tier.
    """
    lowered = (name or "").lower()
    ident = (indicator_id or "").upper()

    # A ratio's aggregation rule follows its NUMERATOR, not its ratio-ness.
    # "Health expenditure (% of GDP)" is a flow ratio: averaging quarterly
    # values understates the annual figure, because both numerator and
    # denominator accumulate. "Debt (% of GDP)" is a stock ratio. Only genuine
    # rates -- growth, inflation, unemployment -- are rate-weighted.
    if unit.dimension.startswith("ratio") or "%" in lowered:
        # Growth rates and shares-of-population are rates first, whatever the
        # ID prefix suggests: "Population growth (annual %)" is SP.POP but is
        # not a stock. Checked before the stock/flow markers for that reason.
        if any(w in lowered for w in ("growth", "inflation", "unemployment", " rate",
                                      "enrollment", "access to", "using the internet")):
            return AggRule.RATE_WEIGHTED, Confidence.HIGH
        # A share of land, population, or similar stock: an average level.
        if any(w in lowered for w in ("% of land", "of land area", "% of total population",
                                      "% of population")):
            return AggRule.STOCK_AVG, Confidence.HIGH
        if any(ident.startswith(m) for m in _STOCK_MARKERS) or any(
            w in lowered for w in ("debt", "broad money", "capitalization", "credit", "stock")
        ):
            return AggRule.STOCK_END, Confidence.HIGH
        if any(ident.startswith(m) for m in _FLOW_MARKERS) or any(
            w in lowered for w in ("expenditure", "investment", "savings", "formation",
                                   "value added", "trade", "exports", "imports")
        ):
            return AggRule.FLOW, Confidence.HIGH
        # Unclassified ratio -- plausible but unverified, so it stays out of
        # the curated tier rather than guessing.
        return AggRule.RATE_WEIGHTED, Confidence.MEDIUM

    if any(w in lowered for w in ("growth", "average", " rate")):
        return AggRule.RATE_WEIGHTED, Confidence.HIGH
    # "per capita" of a flow is still a flow -- GDP per capita accumulates.
    if "per capita" in lowered:
        if unit.dimension.startswith("currency") or any(
            ident.startswith(m) for m in _FLOW_MARKERS
        ):
            return AggRule.FLOW, Confidence.HIGH
        return AggRule.RATE_WEIGHTED, Confidence.MEDIUM

    if any(ident.startswith(m) for m in _STOCK_MARKERS):
        # A population or land-area figure is a level, best summarised by its
        # within-period average rather than an endpoint.
        rule = AggRule.STOCK_AVG if ident.startswith(("SP.POP", "SL.TLF", "AG.LND")) else (
            AggRule.STOCK_END
        )
        return rule, Confidence.HIGH
    if any(ident.startswith(m) for m in _FLOW_MARKERS):
        return AggRule.FLOW, Confidence.HIGH

    if any(w in lowered for w in ("stock", "reserves", "outstanding", "total population")):
        return AggRule.STOCK_END, Confidence.MEDIUM
    if unit.dimension in {"currency", "energy", "mass"}:
        return AggRule.FLOW, Confidence.MEDIUM
    if unit.dimension == "count":
        return AggRule.STOCK_AVG, Confidence.LOW
    return AggRule.FLOW, Confidence.LOW


def propose_stationarity(name: str, unit: Unit) -> Stationarity:
    """Prior on whether a series typically trends.

    Used by validation to flag levels regressions that need a cointegration
    check; a wrong guess here costs a spurious caveat, not a spurious result.
    """
    lowered = (name or "").lower()
    if any(w in lowered for w in ("growth", "annual %", "inflation", "rate")):
        return Stationarity.TYPICALLY_STATIONARY
    if unit.dimension == "ratio":
        return Stationarity.TYPICALLY_STATIONARY
    if unit.dimension in {"currency", "count", "energy", "mass"}:
        return Stationarity.TYPICALLY_TRENDING
    return Stationarity.UNKNOWN


@dataclass(frozen=True, slots=True)
class Proposal:
    """A complete metadata proposal for one indicator."""

    indicator_id: str
    label: str
    unit: UnitProposal
    layer: Layer | None
    layer_confidence: Confidence
    aggregation: AggRule
    aggregation_confidence: Confidence
    stationarity: Stationarity
    description: str = ""

    @property
    def confidence(self) -> Confidence:
        """Overall confidence: the weakest link.

        A proposal is only as good as its least certain component, because a
        right unit with a wrong aggregation rule still produces wrong numbers.
        """
        order = [Confidence.NONE, Confidence.LOW, Confidence.MEDIUM, Confidence.HIGH]
        parts = [self.unit.confidence, self.layer_confidence, self.aggregation_confidence]
        return min(parts, key=order.index)

    @property
    def auto_promotable(self) -> bool:
        """Whether this may enter the curated tier without human review.

        Deliberately strict: everything must be HIGH, the unit must have a real
        dimension, and a layer must have been resolved. Index-valued and
        unparseable indicators never qualify.
        """
        return (
            self.confidence is Confidence.HIGH
            and self.unit.unit.dimension not in {"unknown", "index"}
            and self.layer is not None
        )

    def to_indicator(self, *, curated: bool) -> Indicator:
        from ..types import CurationTier, IndicatorId, SourceId

        return Indicator(
            id=IndicatorId(self.indicator_id),
            label=self.label,
            layer=self.layer or Layer.COMPOSITION,
            curation=CurationTier.CURATED if curated else CurationTier.UNCURATED,
            unit=self.unit.unit if curated else None,
            aggregation_rule=self.aggregation if curated else None,
            stationarity_prior=self.stationarity,
            source_mappings={SourceId("worldbank"): self.indicator_id},
            description=self.description[:500],
        )


def propose(indicator_id: str, name: str, topics: list[str], description: str = "") -> Proposal:
    """Build a full metadata proposal for one indicator."""
    unit = parse_unit(name)
    layer, layer_conf = propose_layer(topics, indicator_id)
    agg, agg_conf = propose_aggregation(name, unit.unit, indicator_id)
    return Proposal(
        indicator_id=indicator_id,
        label=name,
        unit=unit,
        layer=layer,
        layer_confidence=layer_conf,
        aggregation=agg,
        aggregation_confidence=agg_conf,
        stationarity=propose_stationarity(name, unit.unit),
        description=description,
    )
