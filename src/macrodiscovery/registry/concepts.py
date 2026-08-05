"""The concept registry: which indicators measure the same thing.

NY.GDP.MKTP.CD (World Bank, current USD) and PWT.RGDPE (Penn World Table,
PPP-adjusted) both measure gross domestic product. Without a concept linking
them, a search treats two measures of one thing as two independent variables
-- overstating what it found -- and the gauntlet's alternative-source test has
nothing to swap in.

Curation policy: a concept is only worth an entry when at least two of its
members come from DIFFERENT sources with different methodologies -- that is
the pairing the alternative-source test needs. Same-source variants (current
vs constant dollars) are listed as members for identity-awareness, but the
test only swaps across sources.

Deliberately coarse and hand-curated, per the Concept docstring: this is not
an ontology project.
"""

from __future__ import annotations

from ..types import Concept, ConceptId, IndicatorId, Layer

CONCEPTS: tuple[Concept, ...] = (
    Concept(
        id=ConceptId("gross_domestic_product"),
        label="Gross domestic product",
        layer=Layer.PRODUCTION,
        dimension="currency",
        definition="Total value of production; measured by national accounts "
        "(World Bank) and by PPP-adjusted expenditure or output (PWT).",
    ),
    Concept(
        id=ConceptId("population"),
        label="Population",
        layer=Layer.COMPOSITION,
        dimension="count",
        definition="Resident population; WDI mid-year estimates vs PWT.",
    ),
    Concept(
        id=ConceptId("co2_emissions"),
        label="CO2 emissions, territorial",
        layer=Layer.ENVIRONMENT,
        dimension="mass",
        definition="Fossil CO2 emissions; EDGAR-based (World Bank) vs "
        "Global Carbon Project (OWID).",
    ),
    Concept(
        id=ConceptId("co2_emissions_per_capita"),
        label="CO2 emissions per capita",
        layer=Layer.ENVIRONMENT,
        dimension="mass/person",
        broader=ConceptId("co2_emissions"),
    ),
    Concept(
        id=ConceptId("energy_use_per_capita"),
        label="Primary energy use per capita",
        layer=Layer.PHYSICAL,
        dimension="energy/person",
        definition="IEA-based kg-oil-equivalent (World Bank) vs Energy "
        "Institute kWh (OWID); the two differ by a unit conversion "
        "plus methodology.",
    ),
    Concept(
        id=ConceptId("exchange_rate_usd"),
        label="Exchange rate to USD",
        layer=Layer.MONETARY,
        dimension="ratio",
        definition="LCU per USD; IMF official rate (World Bank) vs PWT.",
    ),
    Concept(
        id=ConceptId("investment_share"),
        label="Investment share of GDP",
        layer=Layer.PRODUCTION,
        dimension="ratio",
        definition="Gross capital formation over GDP (World Bank) vs PWT "
        "capital-formation share of real GDP.",
    ),
)

# Concept -> indicators measuring it. Grouped, not paired: three measures of
# GDP are one concept with three members.
CONCEPT_MEMBERS: dict[ConceptId, tuple[IndicatorId, ...]] = {
    ConceptId("gross_domestic_product"): (
        IndicatorId("NY.GDP.MKTP.CD"),
        IndicatorId("NY.GDP.MKTP.KD"),
        IndicatorId("PWT.RGDPE"),
        IndicatorId("PWT.RGDPO"),
        IndicatorId("PWT.RGDPNA"),
    ),
    ConceptId("population"): (
        IndicatorId("SP.POP.TOTL"),
        IndicatorId("PWT.POP"),
    ),
    ConceptId("co2_emissions"): (
        IndicatorId("EN.GHG.CO2.MT.CE.AR5"),
        IndicatorId("OWID.CO2.TOTAL"),
    ),
    ConceptId("co2_emissions_per_capita"): (
        IndicatorId("EN.GHG.CO2.PC.CE.AR5"),
        IndicatorId("OWID.CO2.PER_CAPITA"),
    ),
    ConceptId("energy_use_per_capita"): (
        IndicatorId("EG.USE.PCAP.KG.OE"),
        IndicatorId("OWID.ENERGY.PER_CAPITA"),
    ),
    ConceptId("exchange_rate_usd"): (
        IndicatorId("PA.NUS.FCRF"),
        IndicatorId("PWT.XR"),
    ),
    ConceptId("investment_share"): (
        IndicatorId("NE.GDI.TOTL.ZS"),
        IndicatorId("PWT.CSH_I"),
    ),
}


def _source_of(indicator_id: str) -> str:
    """The source family an indicator id belongs to, by prefix convention.

    World Bank ids have topic prefixes (NY, SP, EG, ...); everything else in
    the store is namespaced (OWID., PWT., FRED., NET., EMBER.).
    """
    head = indicator_id.split(".", 1)[0]
    return head if head in {"OWID", "PWT", "FRED", "NET", "EMBER", "UIS", "GFDD"} else "WB"


def concept_of(indicator_id: str) -> ConceptId | None:
    for cid, members in CONCEPT_MEMBERS.items():
        if indicator_id in members:
            return cid
    return None


def swap_map(names: tuple[str, ...] | list[str]) -> dict[str, str]:
    """variable -> its first cross-source alternative, for the gauntlet.

    Also the list of extra indicators a slice must include: the values of
    this map are columns the alternative-source test will look for.
    """
    out: dict[str, str] = {}
    for name in names:
        alts = alternatives_for(name)
        if alts:
            out[name] = str(alts[0])
    return out


def alternatives_for(indicator_id: str) -> tuple[IndicatorId, ...]:
    """Sibling measurements of the same concept from a DIFFERENT source.

    Same-source variants (current vs constant dollars) are excluded: swapping
    within a source tests the deflator, not the measurement, and a shared
    collection error would survive the swap.
    """
    cid = concept_of(indicator_id)
    if cid is None:
        return ()
    own = _source_of(indicator_id)
    return tuple(
        m for m in CONCEPT_MEMBERS[cid]
        if m != indicator_id and _source_of(m) != own
    )
