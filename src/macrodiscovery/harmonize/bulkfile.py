"""Harmonize bulk-file sources into canonical Observations.

OWID and PWT publish wide tables (one column per variable); Ember publishes
long format (one row per variable). Both shapes reduce to the same tidy
Observation stream, which is the payoff of a tidy storage model.

Curated metadata for these sources is defined here rather than inferred: unlike
WDI's 29,544 indicators, these are small enough to hand-curate, and hand
curation is what lets them enter automated search (ADR-0006).
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime

from ..registry.entities import EntityRegistry
from ..sources.bulkfile import EMBER, OWID_CO2, OWID_ENERGY, PWT, BulkFileSource, PWTSource
from ..sources.cache import CachedResponse, fingerprint
from ..types import (
    AggRule,
    CurationTier,
    Flag,
    Identity,
    Indicator,
    IndicatorId,
    Layer,
    Observation,
    Period,
    Provenance,
    SourceId,
    Stationarity,
    Transformation,
    Unit,
)

# Units used across these sources.
TWH = Unit("energy", None, 3.6e15)  # terawatt-hours -> joules
KWH_PER_PERSON = Unit("energy/person", None, 3.6e6)
MT_CO2 = Unit("mass", None, 1e9)  # million tonnes -> kg
T_CO2_PER_PERSON = Unit("mass/person", None, 1e3)
PERSONS = Unit("count")
USD_2017_PPP = Unit("currency", "USD", 1.0, "ppp_2017")
INDEX = Unit("index")
RATIO = Unit("ratio")
HOURS = Unit("time")


def _c(
    ident: str,
    label: str,
    layer: Layer,
    unit: Unit,
    agg: AggRule,
    source: SourceId,
    native: str,
    stat: Stationarity = Stationarity.TYPICALLY_TRENDING,
    *,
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
        derived_from=tuple(IndicatorId(d) for d in derived_from),
        source_mappings={source: native},
    )


# --- OWID energy -------------------------------------------------------
# A deliberate subset: the columns whose semantics are unambiguous. OWID's 130
# columns include many derived shares and growth rates that would need
# individual review before they could be trusted in automated search.
OWID_ENERGY_MAP: dict[str, Indicator] = {
    "primary_energy_consumption": _c(
        "OWID.ENERGY.PRIMARY", "Primary energy consumption (TWh)", Layer.PHYSICAL,
        TWH, AggRule.FLOW, OWID_ENERGY, "primary_energy_consumption"),
    "energy_per_capita": _c(
        "OWID.ENERGY.PER_CAPITA", "Energy use per capita (kWh)", Layer.PHYSICAL,
        KWH_PER_PERSON, AggRule.FLOW, OWID_ENERGY, "energy_per_capita"),
    "electricity_generation": _c(
        "OWID.ELEC.GENERATION", "Electricity generation (TWh)", Layer.PHYSICAL,
        TWH, AggRule.FLOW, OWID_ENERGY, "electricity_generation"),
    "fossil_electricity": _c(
        "OWID.ELEC.FOSSIL", "Electricity from fossil fuels (TWh)", Layer.PHYSICAL,
        TWH, AggRule.FLOW, OWID_ENERGY, "fossil_electricity"),
    "renewables_electricity": _c(
        "OWID.ELEC.RENEWABLE", "Electricity from renewables (TWh)", Layer.PHYSICAL,
        TWH, AggRule.FLOW, OWID_ENERGY, "renewables_electricity"),
    "nuclear_electricity": _c(
        "OWID.ELEC.NUCLEAR", "Electricity from nuclear (TWh)", Layer.PHYSICAL,
        TWH, AggRule.FLOW, OWID_ENERGY, "nuclear_electricity"),
    "solar_electricity": _c(
        "OWID.ELEC.SOLAR", "Electricity from solar (TWh)", Layer.PHYSICAL,
        TWH, AggRule.FLOW, OWID_ENERGY, "solar_electricity"),
    "wind_electricity": _c(
        "OWID.ELEC.WIND", "Electricity from wind (TWh)", Layer.PHYSICAL,
        TWH, AggRule.FLOW, OWID_ENERGY, "wind_electricity"),
    "hydro_electricity": _c(
        "OWID.ELEC.HYDRO", "Electricity from hydro (TWh)", Layer.PHYSICAL,
        TWH, AggRule.FLOW, OWID_ENERGY, "hydro_electricity"),
    "coal_consumption": _c(
        "OWID.ENERGY.COAL", "Coal consumption (TWh)", Layer.PHYSICAL,
        TWH, AggRule.FLOW, OWID_ENERGY, "coal_consumption"),
    "oil_consumption": _c(
        "OWID.ENERGY.OIL", "Oil consumption (TWh)", Layer.PHYSICAL,
        TWH, AggRule.FLOW, OWID_ENERGY, "oil_consumption"),
    "gas_consumption": _c(
        "OWID.ENERGY.GAS", "Gas consumption (TWh)", Layer.PHYSICAL,
        TWH, AggRule.FLOW, OWID_ENERGY, "gas_consumption"),
    "carbon_intensity_elec": _c(
        "OWID.ELEC.CARBON_INTENSITY", "Carbon intensity of electricity (gCO2/kWh)",
        Layer.ENVIRONMENT, Unit("mass/energy", None, 1e-3 / 3.6e6), AggRule.RATE_WEIGHTED,
        OWID_ENERGY, "carbon_intensity_elec", Stationarity.TYPICALLY_STATIONARY),
}

# --- OWID CO2 ----------------------------------------------------------
OWID_CO2_MAP: dict[str, Indicator] = {
    "co2": _c("OWID.CO2.TOTAL", "CO2 emissions (Mt)", Layer.ENVIRONMENT,
              MT_CO2, AggRule.FLOW, OWID_CO2, "co2"),
    "co2_per_capita": _c("OWID.CO2.PER_CAPITA", "CO2 emissions per capita (t)",
                         Layer.ENVIRONMENT, T_CO2_PER_PERSON, AggRule.FLOW,
                         OWID_CO2, "co2_per_capita"),
    "co2_including_luc": _c("OWID.CO2.INCL_LUC",
                            "CO2 emissions including land-use change (Mt)",
                            Layer.ENVIRONMENT, MT_CO2, AggRule.FLOW,
                            OWID_CO2, "co2_including_luc"),
    "cement_co2": _c("OWID.CO2.CEMENT", "CO2 from cement (Mt)", Layer.ENVIRONMENT,
                     MT_CO2, AggRule.FLOW, OWID_CO2, "cement_co2"),
    "coal_co2": _c("OWID.CO2.COAL", "CO2 from coal (Mt)", Layer.ENVIRONMENT,
                   MT_CO2, AggRule.FLOW, OWID_CO2, "coal_co2"),
    "oil_co2": _c("OWID.CO2.OIL", "CO2 from oil (Mt)", Layer.ENVIRONMENT,
                  MT_CO2, AggRule.FLOW, OWID_CO2, "oil_co2"),
    "gas_co2": _c("OWID.CO2.GAS", "CO2 from gas (Mt)", Layer.ENVIRONMENT,
                  MT_CO2, AggRule.FLOW, OWID_CO2, "gas_co2"),
    "methane": _c("OWID.GHG.METHANE", "Methane emissions (Mt CO2e)", Layer.ENVIRONMENT,
                  MT_CO2, AggRule.FLOW, OWID_CO2, "methane"),
    "nitrous_oxide": _c("OWID.GHG.N2O", "Nitrous oxide emissions (Mt CO2e)",
                        Layer.ENVIRONMENT, MT_CO2, AggRule.FLOW, OWID_CO2, "nitrous_oxide"),
    "total_ghg": _c("OWID.GHG.TOTAL",
                    "Net greenhouse gas emissions incl. land use (Mt CO2e)",
                    Layer.ENVIRONMENT, MT_CO2, AggRule.FLOW, OWID_CO2, "total_ghg"),
    "consumption_co2": _c("OWID.CO2.CONSUMPTION",
                          "Consumption-based CO2 emissions (Mt)", Layer.ENVIRONMENT,
                          MT_CO2, AggRule.FLOW, OWID_CO2, "consumption_co2"),
    "co2_per_gdp": _c("OWID.CO2.PER_GDP", "CO2 per unit GDP (kg per $)",
                      Layer.ENVIRONMENT, Unit("mass/currency", "USD", 1.0, "ppp_2017"),
                      AggRule.RATE_WEIGHTED, OWID_CO2, "co2_per_gdp",
                      Stationarity.TYPICALLY_STATIONARY),
}

# --- Penn World Table --------------------------------------------------
# The production layer's core: TFP, capital stock, and labour share are not
# well covered by WDI.
PWT_MAP: dict[str, Indicator] = {
    "rgdpe": _c("PWT.RGDPE", "Expenditure-side real GDP (PPP, 2017 US$)",
                Layer.MONETARY, Unit("currency", "USD", 1e6, "ppp_2017"),
                AggRule.FLOW, PWT, "rgdpe"),
    "rgdpo": _c("PWT.RGDPO", "Output-side real GDP (PPP, 2017 US$)", Layer.MONETARY,
                Unit("currency", "USD", 1e6, "ppp_2017"), AggRule.FLOW, PWT, "rgdpo"),
    "rgdpna": _c("PWT.RGDPNA", "Real GDP at constant national prices", Layer.MONETARY,
                 Unit("currency", "USD", 1e6, "constant_2017"), AggRule.FLOW, PWT, "rgdpna"),
    "pop": _c("PWT.POP", "Population", Layer.COMPOSITION,
              Unit("count", None, 1e6), AggRule.STOCK_AVG, PWT, "pop"),
    "emp": _c("PWT.EMP", "Number of persons engaged", Layer.PRODUCTION,
              Unit("count", None, 1e6), AggRule.STOCK_AVG, PWT, "emp"),
    "avh": _c("PWT.AVH", "Average annual hours worked", Layer.PRODUCTION,
              HOURS, AggRule.RATE_WEIGHTED, PWT, "avh", Stationarity.TYPICALLY_STATIONARY),
    "hc": _c("PWT.HC", "Human capital index", Layer.INSTITUTIONS, INDEX,
             AggRule.RATE_WEIGHTED, PWT, "hc"),
    "cn": _c("PWT.CN", "Capital stock at current PPPs", Layer.PRODUCTION,
             Unit("currency", "USD", 1e6, "ppp_2017"), AggRule.STOCK_END, PWT, "cn"),
    "rnna": _c("PWT.RNNA", "Capital stock at constant national prices",
               Layer.PRODUCTION, Unit("currency", "USD", 1e6, "constant_2017"),
               AggRule.STOCK_END, PWT, "rnna"),
    "ctfp": _c("PWT.CTFP", "TFP level at current PPPs (USA=1)", Layer.PRODUCTION,
               INDEX, AggRule.RATE_WEIGHTED, PWT, "ctfp", Stationarity.TYPICALLY_STATIONARY),
    "rtfpna": _c("PWT.RTFPNA", "TFP at constant national prices (2017=1)",
                 Layer.PRODUCTION, INDEX, AggRule.RATE_WEIGHTED, PWT, "rtfpna",
                 Stationarity.TYPICALLY_STATIONARY),
    "labsh": _c("PWT.LABSH", "Share of labour compensation in GDP", Layer.PRODUCTION,
                RATIO, AggRule.RATE_WEIGHTED, PWT, "labsh",
                Stationarity.TYPICALLY_STATIONARY),
    "delta": _c("PWT.DELTA", "Average depreciation rate of capital stock",
                Layer.PRODUCTION, RATIO, AggRule.RATE_WEIGHTED, PWT, "delta",
                Stationarity.TYPICALLY_STATIONARY),
    "csh_i": _c("PWT.CSH_I", "Share of gross capital formation in GDP",
                Layer.PRODUCTION, RATIO, AggRule.RATE_WEIGHTED, PWT, "csh_i",
                Stationarity.TYPICALLY_STATIONARY),
    "csh_x": _c("PWT.CSH_X", "Share of merchandise exports in GDP", Layer.TRADE,
                RATIO, AggRule.RATE_WEIGHTED, PWT, "csh_x",
                Stationarity.TYPICALLY_STATIONARY),
    "csh_m": _c("PWT.CSH_M", "Share of merchandise imports in GDP", Layer.TRADE,
                RATIO, AggRule.RATE_WEIGHTED, PWT, "csh_m",
                Stationarity.TYPICALLY_STATIONARY),
    "xr": _c("PWT.XR", "Exchange rate to USD", Layer.MONETARY, RATIO,
             AggRule.RATE_WEIGHTED, PWT, "xr"),
    "pl_gdpo": _c("PWT.PL_GDPO", "Price level of GDP (USA=1)", Layer.MONETARY,
                  INDEX, AggRule.RATE_WEIGHTED, PWT, "pl_gdpo"),
}

# TFP is definitionally a residual of output, capital, and labour. Recording
# the relationship keeps the hypothesis engine from "discovering" it.
_TFP_IDENTITY = Identity(
    expression="PWT.RTFPNA ~ residual(PWT.RGDPNA, PWT.RNNA, PWT.EMP, PWT.LABSH)",
    components=tuple(
        IndicatorId(x) for x in
        ("PWT.RTFPNA", "PWT.RGDPNA", "PWT.RNNA", "PWT.EMP", "PWT.LABSH")
    ),
    note="TFP is computed as a Solow residual from output, capital, and labour: "
    "a relationship between them is construction, not discovery.",
)


def curated_indicators() -> list[Indicator]:
    """Every hand-curated indicator these sources provide."""
    out = [*OWID_ENERGY_MAP.values(), *OWID_CO2_MAP.values()]
    for key, ind in PWT_MAP.items():
        if key in {"rtfpna", "ctfp"}:
            from dataclasses import replace

            ind = replace(ind, identities=(_TFP_IDENTITY,))
        out.append(ind)
    return out


@dataclass
class BulkStats:
    seen: int = 0
    emitted: int = 0
    blank: int = 0
    unknown_entity: int = 0
    aggregate_entity: int = 0
    unmapped_column: int = 0

    def summary(self) -> str:
        return (
            f"{self.emitted} observations emitted from {self.seen} rows "
            f"(dropped: {self.blank} blank, {self.unknown_entity} unknown entity, "
            f"{self.aggregate_entity} aggregate)"
        )


class WideTableHarmonizer:
    """Harmonize a wide table (OWID, PWT) into Observations."""

    def __init__(
        self,
        entities: EntityRegistry,
        source: SourceId,
        column_map: dict[str, Indicator],
        *,
        entity_col: str = "iso_code",
        year_col: str = "year",
        include_aggregates: bool = False,
    ) -> None:
        self.entities = entities
        self.source = source
        self.column_map = column_map
        self.entity_col = entity_col
        self.year_col = year_col
        self.include_aggregates = include_aggregates
        self.stats = BulkStats()

    def harmonize(
        self, rows: Iterator[dict[str, str]], resp: CachedResponse
    ) -> Iterator[Observation]:
        released = resp.retrieved_at.date()
        prov_base = Provenance(
            source=self.source,
            source_series="",
            retrieved_at=resp.retrieved_at,
            request_fingerprint=fingerprint(str(self.source), resp.endpoint, resp.params),
            raw_cache_ref=f"{self.source}/{resp.fingerprint}",
            source_release=None,
        )
        for row in rows:
            self.stats.seen += 1
            code = (row.get(self.entity_col) or "").strip()
            if len(code) != 3:
                # OWID includes regional aggregates with a blank iso_code.
                self.stats.aggregate_entity += 1
                continue
            entity_id = self.entities.resolve(code)
            if entity_id is None:
                self.stats.unknown_entity += 1
                continue
            entity = self.entities.get(entity_id)
            if entity is None:
                self.stats.unknown_entity += 1
                continue
            flags: set[Flag] = set()
            if not entity.is_country:
                if not self.include_aggregates:
                    self.stats.aggregate_entity += 1
                    continue
                flags.add(Flag.AGGREGATE_ENTITY)
            try:
                year = int(float(row[self.year_col]))
            except (KeyError, ValueError, TypeError):
                continue

            for column, indicator in self.column_map.items():
                raw = row.get(column)
                if raw is None or str(raw).strip() in {"", "NA", "nan", "None"}:
                    self.stats.blank += 1
                    continue
                try:
                    value = float(raw)
                except (TypeError, ValueError):
                    self.stats.blank += 1
                    continue
                if value != value:  # NaN
                    self.stats.blank += 1
                    continue

                assert indicator.unit is not None  # curated by construction
                self.stats.emitted += 1
                yield Observation(
                    entity=entity_id,
                    indicator=indicator.id,
                    period=Period.annual(year),
                    value=value,
                    unit=indicator.unit,
                    provenance=Provenance(
                        source=prov_base.source,
                        source_series=column,
                        retrieved_at=prov_base.retrieved_at,
                        request_fingerprint=prov_base.request_fingerprint,
                        raw_cache_ref=prov_base.raw_cache_ref,
                        transformations=(
                            Transformation(
                                kind="entity_resolve",
                                detail=f"{code!r} -> {entity_id}",
                                applied_at=datetime.now(UTC),
                            ),
                        ),
                    ),
                    flags=frozenset(flags),
                    released_at=released,
                )


def harmonize_owid_energy(
    source: BulkFileSource, entities: EntityRegistry
) -> tuple[list[Observation], BulkStats]:
    h = WideTableHarmonizer(entities, OWID_ENERGY, OWID_ENERGY_MAP)
    obs = list(h.harmonize(source.rows(), source.fetch_bulk()))
    return obs, h.stats


def harmonize_owid_co2(
    source: BulkFileSource, entities: EntityRegistry
) -> tuple[list[Observation], BulkStats]:
    h = WideTableHarmonizer(entities, OWID_CO2, OWID_CO2_MAP)
    obs = list(h.harmonize(source.rows(), source.fetch_bulk()))
    return obs, h.stats


def harmonize_pwt(
    source: PWTSource, entities: EntityRegistry
) -> tuple[list[Observation], BulkStats]:
    frame = source.frame()
    rows = (
        {k: ("" if v != v else str(v)) for k, v in rec.items()}  # NaN -> blank
        for rec in frame.to_dict("records")
    )
    h = WideTableHarmonizer(entities, PWT, PWT_MAP, entity_col="countrycode")
    obs = list(h.harmonize(rows, source.fetch_bulk()))
    return obs, h.stats


# --- Ember (long format) ----------------------------------------------
# Ember publishes one row per (area, year, variable) rather than one column per
# variable, so it needs its own path.
EMBER_MAP: dict[tuple[str, str], Indicator] = {
    ("Electricity generation", "Total Generation"): _c(
        "EMBER.ELEC.TOTAL", "Total electricity generation (TWh)", Layer.PHYSICAL,
        TWH, AggRule.FLOW, EMBER, "Electricity generation|Total Generation"),
    ("Electricity generation", "Coal"): _c(
        "EMBER.ELEC.COAL", "Electricity from coal (TWh)", Layer.PHYSICAL,
        TWH, AggRule.FLOW, EMBER, "Electricity generation|Coal"),
    ("Electricity generation", "Gas"): _c(
        "EMBER.ELEC.GAS", "Electricity from gas (TWh)", Layer.PHYSICAL,
        TWH, AggRule.FLOW, EMBER, "Electricity generation|Gas"),
    ("Electricity generation", "Nuclear"): _c(
        "EMBER.ELEC.NUCLEAR", "Electricity from nuclear (TWh)", Layer.PHYSICAL,
        TWH, AggRule.FLOW, EMBER, "Electricity generation|Nuclear"),
    ("Electricity generation", "Solar"): _c(
        "EMBER.ELEC.SOLAR", "Electricity from solar (TWh)", Layer.PHYSICAL,
        TWH, AggRule.FLOW, EMBER, "Electricity generation|Solar"),
    ("Electricity generation", "Wind"): _c(
        "EMBER.ELEC.WIND", "Electricity from wind (TWh)", Layer.PHYSICAL,
        TWH, AggRule.FLOW, EMBER, "Electricity generation|Wind"),
    ("Electricity generation", "Hydro"): _c(
        "EMBER.ELEC.HYDRO", "Electricity from hydro (TWh)", Layer.PHYSICAL,
        TWH, AggRule.FLOW, EMBER, "Electricity generation|Hydro"),
    ("Electricity generation", "Bioenergy"): _c(
        "EMBER.ELEC.BIOENERGY", "Electricity from bioenergy (TWh)", Layer.PHYSICAL,
        TWH, AggRule.FLOW, EMBER, "Electricity generation|Bioenergy"),
    ("Power sector emissions", "Total emissions"): _c(
        "EMBER.EMISSIONS.POWER", "Power sector CO2 emissions (Mt)", Layer.ENVIRONMENT,
        MT_CO2, AggRule.FLOW, EMBER, "Power sector emissions|Total emissions"),
}


class EmberHarmonizer:
    """Harmonize Ember's long-format electricity data."""

    def __init__(self, entities: EntityRegistry, *, include_aggregates: bool = False) -> None:
        self.entities = entities
        self.include_aggregates = include_aggregates
        self.stats = BulkStats()

    def harmonize(
        self, rows: Iterator[dict[str, str]], resp: CachedResponse
    ) -> Iterator[Observation]:
        released = resp.retrieved_at.date()
        for row in rows:
            self.stats.seen += 1
            if (row.get("Area type") or "").strip() != "Country or economy":
                self.stats.aggregate_entity += 1
                continue
            code = (row.get("ISO 3 code") or "").strip()
            if len(code) != 3:
                self.stats.unknown_entity += 1
                continue
            entity_id = self.entities.resolve(code)
            if entity_id is None:
                self.stats.unknown_entity += 1
                continue

            key = ((row.get("Category") or "").strip(), (row.get("Variable") or "").strip())
            indicator = EMBER_MAP.get(key)
            if indicator is None:
                self.stats.unmapped_column += 1
                continue
            # Ember repeats each variable in several units; take the base unit.
            unit_label = (row.get("Unit") or "").strip()
            if unit_label not in {"TWh", "mtCO2"}:
                continue
            raw = (row.get("Value") or "").strip()
            if not raw:
                self.stats.blank += 1
                continue
            try:
                value = float(raw)
            except ValueError:
                self.stats.blank += 1
                continue
            try:
                year = int(row["Year"])
            except (KeyError, ValueError):
                continue

            assert indicator.unit is not None
            self.stats.emitted += 1
            yield Observation(
                entity=entity_id,
                indicator=indicator.id,
                period=Period.annual(year),
                value=value,
                unit=indicator.unit,
                provenance=Provenance(
                    source=EMBER,
                    source_series=f"{key[0]}|{key[1]}",
                    retrieved_at=resp.retrieved_at,
                    request_fingerprint=fingerprint(str(EMBER), resp.endpoint, resp.params),
                    raw_cache_ref=f"{EMBER}/{resp.fingerprint}",
                    transformations=(
                        Transformation(
                            kind="entity_resolve",
                            detail=f"{code!r} -> {entity_id}",
                            applied_at=datetime.now(UTC),
                        ),
                    ),
                ),
                released_at=released,
            )


def harmonize_ember(
    source: BulkFileSource, entities: EntityRegistry
) -> tuple[list[Observation], BulkStats]:
    h = EmberHarmonizer(entities)
    obs = list(h.harmonize(source.rows(), source.fetch_bulk()))
    return obs, h.stats


__all__ = [
    "BulkStats",
    "curated_indicators",
    "harmonize_ember",
    "harmonize_owid_co2",
    "harmonize_owid_energy",
    "harmonize_pwt",
]
