"""Source licensing: what may be redistributed, and what may not.

Per ADR-0005, redistribution is a per-source determination, never a blanket
policy. "Free to use" and "free to redistribute" are different permissions, and
several macro sources grant the first without the second.

This module is the gate. Any export of derived data checks it, so a
restricted source cannot reach a public repository by accident -- the failure
mode that matters, because a licence breach is discovered by the licensor, not
by us.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from ..types import SourceId


class Redistribution(Enum):
    """Whether derived data from a source may be published."""

    PERMITTED = "permitted"  # Open licence, attribution satisfies it
    RESTRICTED = "restricted"  # Terms forbid or limit redistribution
    UNREVIEWED = "unreviewed"  # Not yet checked -- treated as restricted


@dataclass(frozen=True, slots=True)
class SourceLicense:
    source: SourceId
    name: str
    url: str
    redistribution: Redistribution
    attribution: str
    note: str = ""

    @property
    def publishable(self) -> bool:
        return self.redistribution is Redistribution.PERMITTED


# Reviewed against each source's published terms. Anything absent from this
# registry is UNREVIEWED and therefore blocked, so adding a connector cannot
# silently add a publishing permission.
LICENSES: dict[SourceId, SourceLicense] = {
    SourceId("worldbank"): SourceLicense(
        source=SourceId("worldbank"),
        name="CC BY 4.0",
        url="https://datacatalog.worldbank.org/public-licenses",
        redistribution=Redistribution.PERMITTED,
        attribution="World Bank World Development Indicators, CC BY 4.0",
        note="Most WDI data is CC BY 4.0. A few series sourced from third "
        "parties carry separate terms; those are flagged individually.",
    ),
    SourceId("owid"): SourceLicense(
        source=SourceId("owid"),
        name="CC BY 4.0 (compiled)",
        url="https://ourworldindata.org/faqs#can-i-use-or-reproduce-your-data",
        redistribution=Redistribution.UNREVIEWED,
        attribution="Our World in Data",
        note="OWID's own work is CC BY, but it compiles upstream sources "
        "(IHME, Ember, Global Carbon Project) with their own terms. "
        "Redistribution must be decided per dataset, not per source.",
    ),
    SourceId("fred"): SourceLicense(
        source=SourceId("fred"),
        name="Mixed, per-series",
        url="https://fred.stlouisfed.org/legal/",
        redistribution=Redistribution.UNREVIEWED,
        attribution="Federal Reserve Bank of St. Louis (FRED)",
        note="FRED aggregates ~800k series whose terms vary by originating "
        "provider. Some explicitly forbid redistribution. Not uniform, so "
        "no blanket permission is possible. Cacheable and analysable "
        "locally; excluded from dataset/ until reviewed per series.",
    ),
    SourceId("comtrade"): SourceLicense(
        source=SourceId("comtrade"),
        name="UN Comtrade terms",
        url="https://comtrade.un.org/db/help/licenseagreement.aspx",
        redistribution=Redistribution.RESTRICTED,
        attribution="UN Comtrade",
        note="Bulk data redistribution is restricted under the licence "
        "agreement. Derived aggregates may be permissible; unreviewed.",
    ),
    SourceId("ihme"): SourceLicense(
        source=SourceId("ihme"),
        name="IHME Free-of-Charge Non-commercial",
        url="https://www.healthdata.org/Data-tools-practices/data-practices/ihme-free-charge-non-commercial-user-agreement",
        redistribution=Redistribution.RESTRICTED,
        attribution="Institute for Health Metrics and Evaluation",
        note="Non-commercial terms restrict redistribution of the data itself.",
    ),
    SourceId("owid_energy"): SourceLicense(
        source=SourceId("owid_energy"),
        name="CC BY 4.0",
        url="https://ourworldindata.org/faqs#can-i-use-or-reproduce-your-data",
        redistribution=Redistribution.PERMITTED,
        attribution="Our World in Data, Energy dataset (CC BY 4.0); compiled from "
        "Ember and the Energy Institute Statistical Review",
        note="OWID's energy dataset is CC BY 4.0, and its upstream sources "
        "(Ember CC BY 4.0, EI Statistical Review) permit reuse with attribution.",
    ),
    SourceId("owid_co2"): SourceLicense(
        source=SourceId("owid_co2"),
        name="CC BY 4.0",
        url="https://ourworldindata.org/faqs#can-i-use-or-reproduce-your-data",
        redistribution=Redistribution.PERMITTED,
        attribution="Our World in Data, CO2 and Greenhouse Gas Emissions dataset "
        "(CC BY 4.0); compiled from the Global Carbon Project",
        note="Global Carbon Project data is CC BY 4.0.",
    ),
    SourceId("ember"): SourceLicense(
        source=SourceId("ember"),
        name="CC BY 4.0",
        url="https://ember-energy.org/creative-commons/",
        redistribution=Redistribution.PERMITTED,
        attribution="Ember, Yearly Electricity Data (CC BY 4.0)",
    ),
    SourceId("pwt"): SourceLicense(
        source=SourceId("pwt"),
        name="CC BY 4.0",
        url="https://www.rug.nl/ggdc/productivity/pwt/",
        redistribution=Redistribution.PERMITTED,
        attribution="Penn World Table 10.01, Feenstra, Inklaar & Timmer (2015), CC BY 4.0",
    ),
    SourceId("cepii_gravity"): SourceLicense(
        source=SourceId("cepii_gravity"),
        name="Etalab Open Licence 2.0",
        url="https://www.etalab.gouv.fr/wp-content/uploads/2018/11/open-licence.pdf",
        redistribution=Redistribution.PERMITTED,
        attribution=(
            "CEPII Gravity database V202211; Conte, Cotterlaz & Mayer (2022), "
            "CEPII Working Paper 2022-05"
        ),
        note="Etalab 2.0 permits reuse and redistribution with attribution.",
    ),
    SourceId("knomad_remittances"): SourceLicense(
        source=SourceId("knomad_remittances"),
        name="CC BY 4.0 (World Bank Data360)",
        url="https://datacatalog.worldbank.org/public-licenses",
        redistribution=Redistribution.PERMITTED,
        attribution=(
            "World Bank / KNOMAD Bilateral Remittance Estimates, via Data360 "
            "(CC BY 4.0)"
        ),
        note="KNOMAD estimates are World Bank datasets under the open data "
        "licence; estimates, not transactions -- see methodology.",
    ),
    SourceId("undesa_migrant_stock"): SourceLicense(
        source=SourceId("undesa_migrant_stock"),
        name="CC BY 3.0 IGO",
        url="https://www.un.org/development/desa/pd/content/international-migrant-stock",
        redistribution=Redistribution.PERMITTED,
        attribution=(
            "United Nations DESA, Population Division. International Migrant "
            "Stock 2024 (POP/DB/MIG/Stock/Rev.2024), CC BY 3.0 IGO"
        ),
    ),
    SourceId("curated_memberships"): SourceLicense(
        source=SourceId("curated_memberships"),
        name="Public record (hand-curated)",
        url="",
        redistribution=Redistribution.PERMITTED,
        attribution="MacroDiscovery curated institutional memberships",
        note="Accession and exit dates are public record, verified against "
        "the organisations' own published lists; the compilation is ours.",
    ),
}


def license_for(source: SourceId | str) -> SourceLicense:
    """The licence record for a source. Unknown sources are treated as unreviewed."""
    sid = SourceId(str(source))
    known = LICENSES.get(sid)
    if known is not None:
        return known
    return SourceLicense(
        source=sid,
        name="unknown",
        url="",
        redistribution=Redistribution.UNREVIEWED,
        attribution=str(source),
        note="No licence review on record; redistribution blocked by default.",
    )


class RedistributionBlocked(RuntimeError):
    """Raised when an export would publish data whose terms do not permit it."""


def check_publishable(sources: set[SourceId] | set[str]) -> list[SourceLicense]:
    """Assert every source may be redistributed; return their licences.

    Raises rather than filtering silently: an export that quietly drops a
    restricted source would produce an incomplete dataset that looks complete,
    which is a worse failure than refusing to run.
    """
    licenses = [license_for(s) for s in sorted(str(x) for x in sources)]
    blocked = [x for x in licenses if not x.publishable]
    if blocked:
        detail = "\n".join(
            f"  {x.source}: {x.redistribution.value} -- {x.note or x.name}" for x in blocked
        )
        raise RedistributionBlocked(
            "These sources may not be redistributed:\n"
            f"{detail}\n"
            "Review their terms and update macrodiscovery.sources.licenses, "
            "or exclude them from the export."
        )
    return licenses
