"""Indicator registry: the semantics that make automated search safe.

Two tiers (ADR-0006). CURATED indicators carry dimension, unit, aggregation
rule, and identity relationships, and are eligible for automated search.
UNCURATED indicators are stored and queryable but withheld from symbolic
regression, because an indicator without a dimension cannot be dimensionally
checked and one without an identity record cannot be checked for circularity.

The registry is a versioned data file, not code -- an economist can curate an
indicator without writing Python. `CURATED_SEED` below is the starting core;
`load`/`save` handle the file form.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from pathlib import Path

from ..types import (
    AggRule,
    CurationTier,
    Identity,
    Indicator,
    IndicatorId,
    Layer,
    SourceId,
    Stationarity,
    Unit,
)

USD_CURRENT = Unit(dimension="currency", currency="USD", basis="current")
USD_2015 = Unit(dimension="currency", currency="USD", basis="constant_2015")
USD_PPP_2021 = Unit(dimension="currency", currency="USD", basis="ppp_2021")
PERCENT = Unit(dimension="ratio", scale=0.01)
RATIO = Unit(dimension="ratio")
COUNT = Unit(dimension="count")
YEARS = Unit(dimension="time")
PER_CAPITA_USD = Unit(dimension="currency/person", currency="USD", basis="current")


def _i(
    ident: str,
    label: str,
    layer: Layer,
    unit: Unit,
    agg: AggRule,
    stat: Stationarity = Stationarity.TYPICALLY_TRENDING,
    *,
    identities: tuple[Identity, ...] = (),
    derived_from: tuple[str, ...] = (),
) -> Indicator:
    return Indicator(
        id=IndicatorId(ident),
        label=label,
        layer=layer,
        curation=CurationTier.CURATED,
        unit=unit,
        aggregation_rule=agg,
        stationarity_prior=stat,
        identities=identities,
        derived_from=tuple(IndicatorId(d) for d in derived_from),
        source_mappings={SourceId("worldbank"): ident},
    )


# The GDP expenditure identity. Recorded so the hypothesis engine can exclude
# candidates that merely rediscover it -- an R^2 of 0.999 on an accounting
# identity looks like a triumph and is worth nothing.
GDP_EXPENDITURE_IDENTITY = Identity(
    expression=(
        "NY.GDP.MKTP.CD = NE.CON.PRVT.CD + NE.CON.GOVT.CD + NE.GDI.TOTL.CD "
        "+ NE.EXP.GNFS.CD - NE.IMP.GNFS.CD"
    ),
    components=tuple(
        IndicatorId(x)
        for x in (
            "NY.GDP.MKTP.CD",
            "NE.CON.PRVT.CD",
            "NE.CON.GOVT.CD",
            "NE.GDI.TOTL.CD",
            "NE.EXP.GNFS.CD",
            "NE.IMP.GNFS.CD",
        )
    ),
    note="GDP by expenditure. Y = C + G + I + X - M.",
)

TRADE_BALANCE_IDENTITY = Identity(
    expression="NE.RSB.GNFS.CD = NE.EXP.GNFS.CD - NE.IMP.GNFS.CD",
    components=tuple(
        IndicatorId(x) for x in ("NE.RSB.GNFS.CD", "NE.EXP.GNFS.CD", "NE.IMP.GNFS.CD")
    ),
    note="External balance is exports less imports, by definition.",
)

CURATED_SEED: tuple[Indicator, ...] = (
    # --- Layer 1: Monetary -------------------------------------------------
    _i("NY.GDP.MKTP.CD", "GDP (current US$)", Layer.MONETARY, USD_CURRENT, AggRule.FLOW,
       identities=(GDP_EXPENDITURE_IDENTITY,)),
    _i("NY.GDP.MKTP.KD", "GDP (constant 2015 US$)", Layer.MONETARY, USD_2015, AggRule.FLOW),
    _i("NY.GDP.PCAP.CD", "GDP per capita (current US$)", Layer.MONETARY, PER_CAPITA_USD,
       AggRule.FLOW, derived_from=("NY.GDP.MKTP.CD", "SP.POP.TOTL")),
    _i("NY.GDP.PCAP.KD", "GDP per capita (constant 2015 US$)", Layer.MONETARY,
       Unit(dimension="currency/person", currency="USD", basis="constant_2015"),
       AggRule.FLOW, derived_from=("NY.GDP.MKTP.KD", "SP.POP.TOTL")),
    _i("NY.GDP.MKTP.PP.CD", "GDP, PPP (current international $)", Layer.MONETARY,
       USD_PPP_2021, AggRule.FLOW),
    _i("FP.CPI.TOTL.ZG", "Inflation, consumer prices (annual %)", Layer.MONETARY, PERCENT,
       AggRule.RATE_WEIGHTED, Stationarity.TYPICALLY_STATIONARY),
    _i("NY.GDP.DEFL.KD.ZG", "Inflation, GDP deflator (annual %)", Layer.MONETARY, PERCENT,
       AggRule.RATE_WEIGHTED, Stationarity.TYPICALLY_STATIONARY),
    _i("PA.NUS.FCRF", "Official exchange rate (LCU per US$)", Layer.MONETARY,
       Unit(dimension="ratio"), AggRule.RATE_WEIGHTED),
    _i("FM.LBL.BMNY.GD.ZS", "Broad money (% of GDP)", Layer.MONETARY, PERCENT,
       AggRule.STOCK_END, derived_from=("NY.GDP.MKTP.CD",)),
    _i("GC.DOD.TOTL.GD.ZS", "Central government debt, total (% of GDP)", Layer.MONETARY,
       PERCENT, AggRule.STOCK_END, derived_from=("NY.GDP.MKTP.CD",)),
    _i("FR.INR.RINR", "Real interest rate (%)", Layer.MONETARY, PERCENT,
       AggRule.RATE_WEIGHTED, Stationarity.TYPICALLY_STATIONARY),
    # --- Layer 2: Production ----------------------------------------------
    _i("NE.GDI.TOTL.CD", "Gross capital formation (current US$)", Layer.PRODUCTION,
       USD_CURRENT, AggRule.FLOW, identities=(GDP_EXPENDITURE_IDENTITY,)),
    _i("NE.GDI.TOTL.ZS", "Gross capital formation (% of GDP)", Layer.PRODUCTION, PERCENT,
       AggRule.FLOW, derived_from=("NE.GDI.TOTL.CD", "NY.GDP.MKTP.CD")),
    _i("NY.GNS.ICTR.ZS", "Gross savings (% of GDP)", Layer.PRODUCTION, PERCENT,
       AggRule.FLOW, derived_from=("NY.GDP.MKTP.CD",)),
    _i("SL.TLF.TOTL.IN", "Labor force, total", Layer.PRODUCTION, COUNT, AggRule.STOCK_AVG),
    _i("SL.UEM.TOTL.ZS", "Unemployment (% of total labor force)", Layer.PRODUCTION, PERCENT,
       AggRule.RATE_WEIGHTED, Stationarity.TYPICALLY_STATIONARY),
    _i("NE.CON.PRVT.CD", "Household final consumption (current US$)", Layer.PRODUCTION,
       USD_CURRENT, AggRule.FLOW, identities=(GDP_EXPENDITURE_IDENTITY,)),
    _i("NE.CON.GOVT.CD", "General government consumption (current US$)", Layer.PRODUCTION,
       USD_CURRENT, AggRule.FLOW, identities=(GDP_EXPENDITURE_IDENTITY,)),
    # --- Layer 3: Trade ----------------------------------------------------
    _i("NE.EXP.GNFS.CD", "Exports of goods and services (current US$)", Layer.TRADE,
       USD_CURRENT, AggRule.FLOW,
       identities=(GDP_EXPENDITURE_IDENTITY, TRADE_BALANCE_IDENTITY)),
    _i("NE.IMP.GNFS.CD", "Imports of goods and services (current US$)", Layer.TRADE,
       USD_CURRENT, AggRule.FLOW,
       identities=(GDP_EXPENDITURE_IDENTITY, TRADE_BALANCE_IDENTITY)),
    _i("NE.TRD.GNFS.ZS", "Trade (% of GDP)", Layer.TRADE, PERCENT, AggRule.FLOW,
       derived_from=("NE.EXP.GNFS.CD", "NE.IMP.GNFS.CD", "NY.GDP.MKTP.CD")),
    # --- Layer 4: Composition ---------------------------------------------
    _i("NV.AGR.TOTL.ZS", "Agriculture, forestry, fishing, value added (% of GDP)",
       Layer.COMPOSITION, PERCENT, AggRule.FLOW, derived_from=("NY.GDP.MKTP.CD",)),
    _i("NV.IND.TOTL.ZS", "Industry, value added (% of GDP)", Layer.COMPOSITION, PERCENT,
       AggRule.FLOW, derived_from=("NY.GDP.MKTP.CD",)),
    _i("NV.SRV.TOTL.ZS", "Services, value added (% of GDP)", Layer.COMPOSITION, PERCENT,
       AggRule.FLOW, derived_from=("NY.GDP.MKTP.CD",)),
    _i("SP.URB.TOTL.IN.ZS", "Urban population (% of total)", Layer.COMPOSITION, PERCENT,
       AggRule.STOCK_AVG),
    _i("SP.POP.TOTL", "Population, total", Layer.COMPOSITION, COUNT, AggRule.STOCK_AVG),
    _i("SP.POP.GROW", "Population growth (annual %)", Layer.COMPOSITION, PERCENT,
       AggRule.RATE_WEIGHTED, Stationarity.TYPICALLY_STATIONARY,
       derived_from=("SP.POP.TOTL",)),
    _i("SP.DYN.TFRT.IN", "Fertility rate, total (births per woman)", Layer.COMPOSITION,
       Unit(dimension="count/person"), AggRule.RATE_WEIGHTED),
    # --- Layer 5: Physical -------------------------------------------------
    _i("EG.USE.PCAP.KG.OE", "Energy use (kg of oil equivalent per capita)", Layer.PHYSICAL,
       Unit(dimension="energy/person"), AggRule.FLOW),
    _i("EG.USE.COMM.GD.PP.KD", "Energy use per $1,000 GDP (PPP)", Layer.PHYSICAL,
       Unit(dimension="energy/currency"), AggRule.FLOW),
    _i("EG.FEC.RNEW.ZS", "Renewable energy consumption (% of total)", Layer.PHYSICAL,
       PERCENT, AggRule.RATE_WEIGHTED),
    _i("EG.ELC.ACCS.ZS", "Access to electricity (% of population)", Layer.PHYSICAL, PERCENT,
       AggRule.RATE_WEIGHTED),
    _i("AG.LND.AGRI.ZS", "Agricultural land (% of land area)", Layer.PHYSICAL, PERCENT,
       AggRule.STOCK_AVG),
    # --- Layer 6: Environment ---------------------------------------------
    _i("EN.GHG.CO2.MT.CE.AR5", "CO2 emissions (Mt CO2e)", Layer.ENVIRONMENT,
       Unit(dimension="mass", scale=1e9), AggRule.FLOW),
    _i("EN.GHG.CO2.PC.CE.AR5", "CO2 emissions (t CO2e per capita)", Layer.ENVIRONMENT,
       Unit(dimension="mass/person", scale=1e3), AggRule.FLOW),
    _i("EN.ATM.PM25.MC.M3", "PM2.5 air pollution, mean annual exposure", Layer.ENVIRONMENT,
       Unit(dimension="mass/volume"), AggRule.RATE_WEIGHTED),
    _i("AG.LND.FRST.ZS", "Forest area (% of land area)", Layer.ENVIRONMENT, PERCENT,
       AggRule.STOCK_AVG),
    # --- Layer 7: Health ---------------------------------------------------
    _i("SP.DYN.LE00.IN", "Life expectancy at birth (years)", Layer.HEALTH, YEARS,
       AggRule.RATE_WEIGHTED),
    _i("SP.DYN.IMRT.IN", "Mortality rate, infant (per 1,000 live births)", Layer.HEALTH,
       Unit(dimension="ratio", scale=1e-3), AggRule.RATE_WEIGHTED),
    _i("SH.XPD.CHEX.GD.ZS", "Current health expenditure (% of GDP)", Layer.HEALTH, PERCENT,
       AggRule.FLOW, derived_from=("NY.GDP.MKTP.CD",)),
    # --- Layer 8: Innovation ----------------------------------------------
    _i("GB.XPD.RSDV.GD.ZS", "R&D expenditure (% of GDP)", Layer.INNOVATION, PERCENT,
       AggRule.FLOW, derived_from=("NY.GDP.MKTP.CD",)),
    _i("IP.PAT.RESD", "Patent applications, residents", Layer.INNOVATION, COUNT,
       AggRule.FLOW),
    _i("IP.JRN.ARTC.SC", "Scientific and technical journal articles", Layer.INNOVATION,
       COUNT, AggRule.FLOW),
    _i("IT.NET.USER.ZS", "Individuals using the Internet (% of population)",
       Layer.INNOVATION, PERCENT, AggRule.RATE_WEIGHTED),
    # --- Layer 9: Institutions --------------------------------------------
    _i("SE.XPD.TOTL.GD.ZS", "Government expenditure on education (% of GDP)",
       Layer.INSTITUTIONS, PERCENT, AggRule.FLOW, derived_from=("NY.GDP.MKTP.CD",)),
    _i("SE.SEC.ENRR", "School enrollment, secondary (% gross)", Layer.INSTITUTIONS, PERCENT,
       AggRule.RATE_WEIGHTED),
    _i("SE.TER.ENRR", "School enrollment, tertiary (% gross)", Layer.INSTITUTIONS, PERCENT,
       AggRule.RATE_WEIGHTED),
    # --- Layer 10: Financial ----------------------------------------------
    _i("BX.KLT.DINV.WD.GD.ZS", "Foreign direct investment, net inflows (% of GDP)",
       Layer.FINANCIAL, PERCENT, AggRule.FLOW, derived_from=("NY.GDP.MKTP.CD",)),
    _i("FS.AST.PRVT.GD.ZS", "Domestic credit to private sector (% of GDP)", Layer.FINANCIAL,
       PERCENT, AggRule.STOCK_END, derived_from=("NY.GDP.MKTP.CD",)),
    _i("CM.MKT.LCAP.GD.ZS", "Market capitalization of listed companies (% of GDP)",
       Layer.FINANCIAL, PERCENT, AggRule.STOCK_END, derived_from=("NY.GDP.MKTP.CD",)),
)


class IndicatorRegistry:
    """Indicator metadata, tiered by curation status."""

    def __init__(self, indicators: Iterable[Indicator] = ()) -> None:
        self._by_id: dict[IndicatorId, Indicator] = {i.id: i for i in indicators}

    def add(self, indicator: Indicator) -> None:
        self._by_id[indicator.id] = indicator

    def get(self, indicator_id: str) -> Indicator | None:
        return self._by_id.get(IndicatorId(indicator_id))

    def searchable(self) -> list[Indicator]:
        """Indicators eligible for automated search.

        The whole point of the tiering: everything here has a dimension and an
        identity record, so the anti-spurious filters actually work.
        """
        return sorted((i for i in self._by_id.values() if i.searchable), key=lambda i: i.id)

    def by_layer(self, layer: Layer, *, searchable_only: bool = False) -> list[Indicator]:
        return sorted(
            (
                i
                for i in self._by_id.values()
                if i.layer is layer and (i.searchable or not searchable_only)
            ),
            key=lambda i: i.id,
        )

    def coverage(self) -> dict[Layer, tuple[int, int]]:
        """(curated, total) per layer.

        Reported so a thin layer is visible rather than mistaken for evidence of
        absence -- see ADR-0006.
        """
        out: dict[Layer, tuple[int, int]] = {}
        for layer in Layer:
            items = [i for i in self._by_id.values() if i.layer is layer]
            out[layer] = (sum(1 for i in items if i.searchable), len(items))
        return out

    def identity_partners(self, indicator_id: str) -> set[IndicatorId]:
        """Indicators definitionally linked to this one.

        Used by the hypothesis engine to exclude candidates that would merely
        rediscover an accounting identity.
        """
        ind = self.get(indicator_id)
        if ind is None:
            return set()
        partners: set[IndicatorId] = set()
        for identity in ind.identities:
            partners.update(identity.components)
        partners.update(ind.derived_from)
        for other in self._by_id.values():
            if ind.id in other.derived_from:
                partners.add(other.id)
        partners.discard(ind.id)
        return partners

    def __len__(self) -> int:
        return len(self._by_id)

    def __iter__(self) -> Iterator[Indicator]:
        return iter(sorted(self._by_id.values(), key=lambda i: i.id))

    # -- persistence -------------------------------------------------------

    def save(self, path: Path | str) -> None:
        rows = []
        for i in self:
            rows.append(
                {
                    "id": i.id,
                    "label": i.label,
                    "layer": i.layer.name,
                    "curation": i.curation.value,
                    "unit": (
                        None
                        if i.unit is None
                        else {
                            "dimension": i.unit.dimension,
                            "currency": i.unit.currency,
                            "scale": i.unit.scale,
                            "basis": i.unit.basis,
                        }
                    ),
                    "aggregation_rule": i.aggregation_rule.value if i.aggregation_rule else None,
                    "stationarity_prior": i.stationarity_prior.value,
                    "identities": [
                        {"expression": x.expression, "components": list(x.components),
                         "note": x.note}
                        for x in i.identities
                    ],
                    "derived_from": list(i.derived_from),
                    "source_mappings": {str(k): v for k, v in i.source_mappings.items()},
                    "description": i.description,
                }
            )
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(rows, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path | str) -> IndicatorRegistry:
        rows = json.loads(Path(path).read_text(encoding="utf-8"))
        out = []
        for r in rows:
            u = r.get("unit")
            out.append(
                Indicator(
                    id=IndicatorId(r["id"]),
                    label=r["label"],
                    layer=Layer[r["layer"]],
                    curation=CurationTier(r["curation"]),
                    unit=(
                        Unit(
                            dimension=u["dimension"],
                            currency=u.get("currency"),
                            scale=u.get("scale", 1.0),
                            basis=u.get("basis"),
                        )
                        if u
                        else None
                    ),
                    aggregation_rule=(
                        AggRule(r["aggregation_rule"]) if r.get("aggregation_rule") else None
                    ),
                    stationarity_prior=Stationarity(r.get("stationarity_prior", "unknown")),
                    identities=tuple(
                        Identity(
                            expression=x["expression"],
                            components=tuple(IndicatorId(c) for c in x["components"]),
                            note=x.get("note", ""),
                        )
                        for x in r.get("identities", ())
                    ),
                    derived_from=tuple(IndicatorId(d) for d in r.get("derived_from", ())),
                    source_mappings={
                        SourceId(k): v for k, v in (r.get("source_mappings") or {}).items()
                    },
                    description=r.get("description", ""),
                )
            )
        return cls(out)

    @classmethod
    def seeded(cls) -> IndicatorRegistry:
        """Registry with the curated core loaded."""
        return cls(CURATED_SEED)
