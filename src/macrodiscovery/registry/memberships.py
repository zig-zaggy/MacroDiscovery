"""Hand-curated institutional memberships, as dated relations.

Blocs are the conditioning variables macro analysis keeps reaching for: "does
this hold inside the euro area?", "did accession change the trade pattern?".
Encoding membership as `MEMBER_OF` relations makes those questions queryable
instead of hard-coded, and per-bloc analysis gets its populations from the
graph rather than from a list pasted into a script.

Curation policy, per ADR-0006: only organisations whose full accession history
is short and unambiguous are encoded here -- EU, euro area, OPEC, OECD. WTO
membership (164 members, many contested accession dates) is deliberately NOT
hand-encoded; it arrives with the CEPII Gravity ingest, where it is data
rather than recollection.

Membership is annual-granularity: a country is recorded as a member for every
year from accession through exit (or the horizon). Sub-year precision is noted
where it matters (Brexit took effect 2020-01-31, so GBR's last member-year is
recorded as 2019).

Dates verified against the organisations' own published accession lists.
"""

from __future__ import annotations

from collections.abc import Iterator
from datetime import UTC, datetime

from ..types import (
    Entity,
    EntityId,
    EntityKind,
    Period,
    Provenance,
    Relation,
    RelationKind,
    SourceId,
    Unit,
)

CURATED = SourceId("curated_memberships")

# The horizon through which open-ended memberships are materialised. Bumped
# when the data is reviewed, not computed from the clock: a member-year is a
# curated claim, and claims should not silently appear as time passes.
HORIZON = 2025

MEMBERSHIP = Unit("membership")

# Organisations that are relation targets but not World Bank aggregates.
# EUU (European Union) and EMU (Euro area) already exist in the entity
# registry as World Bank aggregates and are reused, not redefined.
ORGANIZATIONS: tuple[Entity, ...] = (
    Entity(id=EntityId("OPC"), name="OPEC", kind=EntityKind.AGGREGATE),
    Entity(id=EntityId("WTO"), name="World Trade Organization", kind=EntityKind.AGGREGATE),
)

# (member, organisation, first_member_year, last_member_year | None)
# None = still a member as of the horizon.
MEMBERSHIPS: tuple[tuple[str, str, int, int | None], ...] = (
    # --- European Union (founding six joined the EEC, 1958) -------------
    ("BEL", "EUU", 1958, None), ("DEU", "EUU", 1958, None),
    ("FRA", "EUU", 1958, None), ("ITA", "EUU", 1958, None),
    ("LUX", "EUU", 1958, None), ("NLD", "EUU", 1958, None),
    ("DNK", "EUU", 1973, None), ("IRL", "EUU", 1973, None),
    # Brexit took effect 2020-01-31; at annual granularity the last full
    # member-year is 2019.
    ("GBR", "EUU", 1973, 2019),
    ("GRC", "EUU", 1981, None),
    ("ESP", "EUU", 1986, None), ("PRT", "EUU", 1986, None),
    ("AUT", "EUU", 1995, None), ("FIN", "EUU", 1995, None),
    ("SWE", "EUU", 1995, None),
    ("CYP", "EUU", 2004, None), ("CZE", "EUU", 2004, None),
    ("EST", "EUU", 2004, None), ("HUN", "EUU", 2004, None),
    ("LTU", "EUU", 2004, None), ("LVA", "EUU", 2004, None),
    ("MLT", "EUU", 2004, None), ("POL", "EUU", 2004, None),
    ("SVK", "EUU", 2004, None), ("SVN", "EUU", 2004, None),
    ("BGR", "EUU", 2007, None), ("ROU", "EUU", 2007, None),
    ("HRV", "EUU", 2013, None),
    # --- Euro area (year the euro became the currency) ------------------
    ("AUT", "EMU", 1999, None), ("BEL", "EMU", 1999, None),
    ("DEU", "EMU", 1999, None), ("ESP", "EMU", 1999, None),
    ("FIN", "EMU", 1999, None), ("FRA", "EMU", 1999, None),
    ("IRL", "EMU", 1999, None), ("ITA", "EMU", 1999, None),
    ("LUX", "EMU", 1999, None), ("NLD", "EMU", 1999, None),
    ("PRT", "EMU", 1999, None),
    ("GRC", "EMU", 2001, None),
    ("SVN", "EMU", 2007, None),
    ("CYP", "EMU", 2008, None), ("MLT", "EMU", 2008, None),
    ("SVK", "EMU", 2009, None),
    ("EST", "EMU", 2011, None),
    ("LVA", "EMU", 2014, None),
    ("LTU", "EMU", 2015, None),
    ("HRV", "EMU", 2023, None),
    # --- OPEC (with exits and re-entries; each interval is its own row) --
    ("IRN", "OPC", 1960, None), ("IRQ", "OPC", 1960, None),
    ("KWT", "OPC", 1960, None), ("SAU", "OPC", 1960, None),
    ("VEN", "OPC", 1960, None),
    # Qatar left effective 2019-01-01.
    ("QAT", "OPC", 1961, 2018),
    # Indonesia: suspended its membership 2009-01, reactivated 2016-01,
    # suspended again 2016-11-30 -- 2016 was a member-year.
    ("IDN", "OPC", 1962, 2008), ("IDN", "OPC", 2016, 2016),
    ("LBY", "OPC", 1962, None),
    ("ARE", "OPC", 1967, None),
    ("DZA", "OPC", 1969, None),
    ("NGA", "OPC", 1971, None),
    # Ecuador left 1993-01, rejoined 2007-10, left effective 2020-01-01.
    ("ECU", "OPC", 1973, 1992), ("ECU", "OPC", 2007, 2019),
    # Gabon left 1995-01, rejoined 2016-07.
    ("GAB", "OPC", 1975, 1994), ("GAB", "OPC", 2016, None),
    # Angola left effective 2024-01-01.
    ("AGO", "OPC", 2007, 2023),
    ("GNQ", "OPC", 2017, None),
    ("COG", "OPC", 2018, None),
    # --- OECD (OED is the World Bank aggregate id) ----------------------
    ("AUT", "OED", 1961, None), ("BEL", "OED", 1961, None),
    ("CAN", "OED", 1961, None), ("DNK", "OED", 1961, None),
    ("FRA", "OED", 1961, None), ("DEU", "OED", 1961, None),
    ("GRC", "OED", 1961, None), ("ISL", "OED", 1961, None),
    ("IRL", "OED", 1961, None), ("ITA", "OED", 1961, None),
    ("LUX", "OED", 1961, None), ("NLD", "OED", 1961, None),
    ("NOR", "OED", 1961, None), ("PRT", "OED", 1961, None),
    ("ESP", "OED", 1961, None), ("SWE", "OED", 1961, None),
    ("CHE", "OED", 1961, None), ("TUR", "OED", 1961, None),
    ("GBR", "OED", 1961, None), ("USA", "OED", 1961, None),
    ("JPN", "OED", 1964, None),
    ("FIN", "OED", 1969, None),
    ("AUS", "OED", 1971, None),
    ("NZL", "OED", 1973, None),
    ("MEX", "OED", 1994, None),
    ("CZE", "OED", 1995, None),
    ("HUN", "OED", 1996, None), ("KOR", "OED", 1996, None),
    ("POL", "OED", 1996, None),
    ("SVK", "OED", 2000, None),
    ("CHL", "OED", 2010, None), ("EST", "OED", 2010, None),
    ("ISR", "OED", 2010, None), ("SVN", "OED", 2010, None),
    ("LVA", "OED", 2016, None),
    ("LTU", "OED", 2018, None),
    ("COL", "OED", 2020, None),
    ("CRI", "OED", 2021, None),
)


def membership_relations(*, horizon: int = HORIZON) -> Iterator[Relation]:
    """Materialise the intervals into one relation per member-year.

    Direction is member -> organisation: membership is something a country
    holds in an institution, matching the reading of every other kind
    (exports TO, remits TO, is a member OF).
    """
    now = datetime.now(UTC)
    for member, org, start, end in MEMBERSHIPS:
        for year in range(start, min(end or horizon, horizon) + 1):
            yield Relation(
                source=EntityId(member),
                target=EntityId(org),
                kind=RelationKind.MEMBER_OF,
                period=Period.annual(year),
                value=1.0,
                unit=MEMBERSHIP,
                provenance=Provenance(
                    source=CURATED,
                    source_series=f"{org}:{member}",
                    retrieved_at=now,
                    request_fingerprint=f"curated/{org}/{member}/{start}",
                    raw_cache_ref=f"{CURATED}/{org}/{member}",
                ),
            )


def members_of(
    relations,  # RelationStore; untyped to avoid a circular import
    org: str,
    year: int,
) -> list[str]:
    """The bloc's membership in a given year, from the stored relations."""
    df = relations.read(["member_of"], start=year, end=year)
    if df.empty:
        return []
    return sorted(df[df["target"] == org]["source"].unique())
