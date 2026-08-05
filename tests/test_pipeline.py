"""End-to-end tests: cache, harmonization, storage, and provenance.

The provenance and aggregate-exclusion tests here are the ones that matter
most. They check properties the whole design rests on, and both would fail
silently in production rather than raising.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from macrodiscovery.graph.store import ObservationStore
from macrodiscovery.harmonize.worldbank import WorldBankHarmonizer, entities_from_worldbank
from macrodiscovery.registry.entities import EntityRegistry
from macrodiscovery.registry.indicators import IndicatorRegistry
from macrodiscovery.sources.cache import RawCache, fingerprint
from macrodiscovery.sources.worldbank import WBEntity, WorldBankSource
from macrodiscovery.types import EntityKind, Flag, Layer

WB_ENTITIES = [
    WBEntity("BRA", "BR", "Brazil", "Latin America & Caribbean", "Upper middle income", False),
    WBEntity("DEU", "DE", "Germany", "Europe & Central Asia", "High income", False),
    WBEntity("USA", "US", "United States", "North America", "High income", False),
    WBEntity("EUU", "EU", "European Union", "Aggregates", "", True),
    WBEntity("WLD", "1W", "World", "Aggregates", "", True),
]


def _wb_payload(indicator: str, rows: list[tuple[str, str, float | None]]) -> bytes:
    """A World Bank API response, in the real shape."""
    return json.dumps(
        [
            {"page": 1, "pages": 1, "per_page": 1000, "total": len(rows),
             "lastupdated": "2026-07-13"},
            [
                {
                    "indicator": {"id": indicator, "value": indicator},
                    "country": {"id": iso3[:2], "value": iso3},
                    "countryiso3code": iso3,
                    "date": date,
                    "value": value,
                    "unit": "",
                    "obs_status": "",
                    "decimal": 0,
                }
                for iso3, date, value in rows
            ],
        ]
    ).encode()


@pytest.fixture
def registries() -> tuple[EntityRegistry, IndicatorRegistry]:
    entities = EntityRegistry.with_historical(entities_from_worldbank(WB_ENTITIES))
    return entities, IndicatorRegistry.seeded()


@pytest.fixture
def source(tmp_path: Path) -> WorldBankSource:
    cache = RawCache(tmp_path / "cache")
    endpoint = "country/all/indicator/NY.GDP.MKTP.CD"
    params = {"format": "json", "per_page": 1000, "date": "2015:2016", "page": 1}
    cache.put(
        "worldbank",
        endpoint,
        params,
        _wb_payload(
            "NY.GDP.MKTP.CD",
            [
                ("BRA", "2016", 1.8e12),
                ("BRA", "2015", 1.8e12),
                ("DEU", "2016", 3.5e12),
                ("DEU", "2015", None),  # null -> no Observation
                ("EUU", "2016", 1.4e13),  # aggregate -> excluded
                ("WLD", "2016", 7.6e13),  # aggregate -> excluded
            ],
        ),
    )
    return WorldBankSource(cache, offline=True)


class TestCache:
    def test_fingerprint_is_order_independent(self) -> None:
        """Otherwise the cache misses on requests it already holds."""
        a = fingerprint("wb", "e", {"b": 2, "a": 1})
        b = fingerprint("wb", "e", {"a": 1, "b": 2})
        assert a == b

    def test_fingerprint_distinguishes_params(self) -> None:
        assert fingerprint("wb", "e", {"a": 1}) != fingerprint("wb", "e", {"a": 2})

    def test_roundtrip(self, tmp_path: Path) -> None:
        cache = RawCache(tmp_path)
        cache.put("wb", "endpoint", {"x": 1}, b'{"hello": 1}')
        fp = fingerprint("wb", "endpoint", {"x": 1})
        got = cache.get("wb", fp)
        assert got is not None
        assert got.json() == {"hello": 1}

    def test_miss_returns_none(self, tmp_path: Path) -> None:
        assert RawCache(tmp_path).get("wb", "nonexistent") is None


class TestHarmonization:
    def test_aggregates_excluded_by_default(
        self, source: WorldBankSource, registries: tuple[EntityRegistry, IndicatorRegistry]
    ) -> None:
        """The single easiest way to contaminate a cross-country panel."""
        entities, indicators = registries
        h = WorldBankHarmonizer(entities, indicators)
        obs = list(h.harmonize(source.series("NY.GDP.MKTP.CD", start=2015, end=2016)))
        assert {str(o.entity) for o in obs} == {"BRA", "DEU"}
        assert h.stats.aggregate_entity == 2

    def test_aggregates_flagged_when_included(
        self, source: WorldBankSource, registries: tuple[EntityRegistry, IndicatorRegistry]
    ) -> None:
        entities, indicators = registries
        h = WorldBankHarmonizer(entities, indicators, include_aggregates=True)
        obs = list(h.harmonize(source.series("NY.GDP.MKTP.CD", start=2015, end=2016)))
        aggregates = [o for o in obs if Flag.AGGREGATE_ENTITY in o.flags]
        assert {str(o.entity) for o in aggregates} == {"EUU", "WLD"}

    def test_nulls_produce_no_observation(
        self, source: WorldBankSource, registries: tuple[EntityRegistry, IndicatorRegistry]
    ) -> None:
        """A gap is the absence of a record, never a zero or a NaN."""
        entities, indicators = registries
        h = WorldBankHarmonizer(entities, indicators)
        obs = list(h.harmonize(source.series("NY.GDP.MKTP.CD", start=2015, end=2016)))
        assert not [o for o in obs if str(o.entity) == "DEU" and o.period.year == 2015]
        assert h.stats.null_value == 1

    def test_provenance_is_complete(
        self, source: WorldBankSource, registries: tuple[EntityRegistry, IndicatorRegistry]
    ) -> None:
        """Every observation must trace back to a specific cached response."""
        entities, indicators = registries
        h = WorldBankHarmonizer(entities, indicators)
        obs = list(h.harmonize(source.series("NY.GDP.MKTP.CD", start=2015, end=2016)))
        assert obs
        for o in obs:
            p = o.provenance
            assert p.source == "worldbank"
            assert p.source_series == "NY.GDP.MKTP.CD"
            assert p.raw_cache_ref.startswith("worldbank/")
            assert p.request_fingerprint
            assert p.source_release == "2026-07-13"
            assert any(t.kind == "entity_resolve" for t in p.transformations)

    def test_curated_indicator_gets_real_unit(
        self, source: WorldBankSource, registries: tuple[EntityRegistry, IndicatorRegistry]
    ) -> None:
        entities, indicators = registries
        h = WorldBankHarmonizer(entities, indicators)
        obs = list(h.harmonize(source.series("NY.GDP.MKTP.CD", start=2015, end=2016)))
        assert obs[0].unit.dimension == "currency"
        assert obs[0].unit.currency == "USD"
        assert obs[0].unit.basis == "current"


class TestStore:
    def test_roundtrip_preserves_provenance(
        self, tmp_path: Path, source: WorldBankSource,
        registries: tuple[EntityRegistry, IndicatorRegistry],
    ) -> None:
        """Storage must not be where provenance goes to die."""
        entities, indicators = registries
        h = WorldBankHarmonizer(entities, indicators)
        original = list(h.harmonize(source.series("NY.GDP.MKTP.CD", start=2015, end=2016)))
        store = ObservationStore(tmp_path / "store")
        store.write(original)

        restored = store.observations()
        assert len(restored) == len(original)
        by_key = {(str(o.entity), o.period.year): o for o in restored}
        for o in original:
            r = by_key[(str(o.entity), o.period.year)]
            assert r.value == o.value
            assert r.unit == o.unit
            # Compare provenance whole: asserting field-by-field is how a
            # dropped field survives a passing test.
            assert r.provenance == o.provenance

    def test_transformations_survive_roundtrip(
        self, tmp_path: Path, source: WorldBankSource,
        registries: tuple[EntityRegistry, IndicatorRegistry],
    ) -> None:
        """Transformations are the replayable half of provenance.

        Without them, `raw_cache_ref` points at a payload nobody can turn back
        into the stored value -- which is most of what provenance is for.
        """
        entities, indicators = registries
        h = WorldBankHarmonizer(entities, indicators)
        original = list(h.harmonize(source.series("NY.GDP.MKTP.CD", start=2015, end=2016)))
        store = ObservationStore(tmp_path / "store")
        store.write(original)

        for r in store.observations():
            kinds = [t.kind for t in r.provenance.transformations]
            assert "entity_resolve" in kinds
            assert all(t.detail for t in r.provenance.transformations)

    def test_dataset_version_is_stable_and_sensitive(
        self, tmp_path: Path, source: WorldBankSource,
        registries: tuple[EntityRegistry, IndicatorRegistry],
    ) -> None:
        """Reproducibility depends on this hash meaning what it claims."""
        entities, indicators = registries
        h = WorldBankHarmonizer(entities, indicators)
        obs = list(h.harmonize(source.series("NY.GDP.MKTP.CD", start=2015, end=2016)))
        store = ObservationStore(tmp_path / "store")
        store.write(obs)
        v1 = store.dataset_version()
        assert v1 == store.dataset_version()  # stable

        store.write(
            [
                type(obs[0])(
                    entity=obs[0].entity,
                    indicator=obs[0].indicator,
                    period=type(obs[0].period)(1999),
                    value=42.0,
                    unit=obs[0].unit,
                    provenance=obs[0].provenance,
                )
            ]
        )
        assert store.dataset_version() != v1  # sensitive

    def test_panel_reports_missingness(
        self, tmp_path: Path, source: WorldBankSource,
        registries: tuple[EntityRegistry, IndicatorRegistry],
    ) -> None:
        entities, indicators = registries
        h = WorldBankHarmonizer(entities, indicators)
        obs = list(h.harmonize(source.series("NY.GDP.MKTP.CD", start=2015, end=2016)))
        store = ObservationStore(tmp_path / "store")
        store.write(obs)
        panel = store.panel(["NY.GDP.MKTP.CD"])
        assert not panel.frame.empty
        assert panel.dataset_version
        assert set(panel.entities) == {"BRA", "DEU"}


class TestRegistries:
    def test_countries_exclude_aggregates(
        self, registries: tuple[EntityRegistry, IndicatorRegistry]
    ) -> None:
        entities, _ = registries
        assert {e.id for e in entities.countries()} == {"BRA", "DEU", "USA"}
        assert {e.id for e in entities.aggregates()} == {"EUU", "WLD"}

    def test_historical_entities_seeded(
        self, registries: tuple[EntityRegistry, IndicatorRegistry]
    ) -> None:
        entities, _ = registries
        ussr = entities.get("SUN")
        assert ussr is not None
        assert ussr.kind is EntityKind.HISTORICAL
        assert "RUS" in ussr.successors

    def test_discontinuity_detection(
        self, registries: tuple[EntityRegistry, IndicatorRegistry]
    ) -> None:
        """A relationship fitted across 1990 Germany spans a definitional change."""
        from macrodiscovery.types import Period

        entities, _ = registries
        spans = entities.spans_discontinuity("DEU", Period.annual(1985), Period.annual(1995))
        assert spans and "Reunification" in spans[0]
        assert not entities.spans_discontinuity(
            "DEU", Period.annual(1991), Period.annual(1995)
        )

    def test_alias_resolution(
        self, registries: tuple[EntityRegistry, IndicatorRegistry]
    ) -> None:
        entities, _ = registries
        assert entities.resolve("BRA") == "BRA"
        assert entities.resolve("BR") == "BRA"
        assert entities.resolve("Brazil") == "BRA"
        assert entities.resolve("Atlantis") is None

    def test_all_seed_indicators_are_curated(
        self, registries: tuple[EntityRegistry, IndicatorRegistry]
    ) -> None:
        _, indicators = registries
        assert len(indicators) == len(indicators.searchable())

    def test_seed_covers_all_ten_layers(
        self, registries: tuple[EntityRegistry, IndicatorRegistry]
    ) -> None:
        """Phase 1's promise is breadth across every layer."""
        _, indicators = registries
        coverage = indicators.coverage()
        uncovered = [layer.name for layer in Layer if coverage[layer][0] == 0]
        assert not uncovered, f"layers with no curated indicator: {uncovered}"

    def test_identity_partners_found(
        self, registries: tuple[EntityRegistry, IndicatorRegistry]
    ) -> None:
        """The filter that stops the engine rediscovering Y = C + I + G + NX."""
        _, indicators = registries
        partners = indicators.identity_partners("NY.GDP.MKTP.CD")
        assert "NE.CON.PRVT.CD" in partners
        assert "NE.EXP.GNFS.CD" in partners
        assert "NY.GDP.MKTP.CD" not in partners

    def test_derived_indicators_link_back(
        self, registries: tuple[EntityRegistry, IndicatorRegistry]
    ) -> None:
        """Circularity guard: per-capita GDP must not 'predict' GDP."""
        _, indicators = registries
        partners = indicators.identity_partners("NY.GDP.PCAP.CD")
        assert "NY.GDP.MKTP.CD" in partners
        assert "SP.POP.TOTL" in partners

    def test_registry_roundtrip(
        self, tmp_path: Path, registries: tuple[EntityRegistry, IndicatorRegistry]
    ) -> None:
        entities, indicators = registries
        indicators.save(tmp_path / "ind.json")
        entities.save(tmp_path / "ent.json")
        ri = IndicatorRegistry.load(tmp_path / "ind.json")
        re_ = EntityRegistry.load(tmp_path / "ent.json")
        assert len(ri) == len(indicators)
        assert len(re_) == len(entities)
        gdp = ri.get("NY.GDP.MKTP.CD")
        assert gdp is not None and gdp.unit is not None
        assert gdp.unit.basis == "current"
        assert gdp.identities


class TestOfflineMode:
    def test_offline_raises_on_cache_miss(self, tmp_path: Path) -> None:
        """Better a clear error than a silent network call in a 'reproducible' run."""
        from macrodiscovery.sources.base import FetchError

        src = WorldBankSource(RawCache(tmp_path), offline=True)
        with pytest.raises(FetchError, match="offline"):
            list(src.series("NY.GDP.MKTP.CD"))


class TestWriteDurability:
    """A truncated Parquet file is not merely incomplete -- it is unreadable,
    taking the whole series with it. These guard the two ways that happened."""

    def test_write_is_atomic(self, tmp_path: Path) -> None:
        """No temporary files may survive a successful write."""

        from macrodiscovery.types import (
            EntityId,
            IndicatorId,
            Observation,
            Period,
            Provenance,
            SourceId,
            Unit,
        )

        store = ObservationStore(tmp_path / "store")
        prov = Provenance(
            source=SourceId("test"), source_series="X",
            retrieved_at=datetime(2026, 1, 1, tzinfo=UTC),
            request_fingerprint="f", raw_cache_ref="test/f",
        )
        store.write([
            Observation(
                entity=EntityId("USA"), indicator=IndicatorId("X"),
                period=Period.annual(2020), value=1.0,
                unit=Unit("currency", "USD"), provenance=prov,
            )
        ])
        leftovers = list((tmp_path / "store").rglob("*.tmp*"))
        assert not leftovers, f"temporary files left behind: {leftovers}"

    def test_corrupt_file_warns_and_does_not_hide_the_rest(
        self, tmp_path: Path
    ) -> None:
        """One damaged indicator must not take down every query -- but the
        skip must be loud, or an incomplete panel looks complete."""
        import warnings

        from macrodiscovery.types import (
            EntityId,
            IndicatorId,
            Observation,
            Period,
            Provenance,
            SourceId,
            Unit,
        )

        store = ObservationStore(tmp_path / "store")
        prov = Provenance(
            source=SourceId("test"), source_series="X",
            retrieved_at=datetime(2026, 1, 1, tzinfo=UTC),
            request_fingerprint="f", raw_cache_ref="test/f",
        )
        for ind in ("GOOD", "BAD"):
            store.write([
                Observation(
                    entity=EntityId("USA"), indicator=IndicatorId(ind),
                    period=Period.annual(2020), value=1.0,
                    unit=Unit("currency", "USD"), provenance=prov,
                )
            ])
        # Truncate one file the way an interrupted write would.
        (tmp_path / "store" / "indicator=BAD" / "data.parquet").write_bytes(b"PAR1garbage")

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            df = store.read()
        assert len(df) == 1
        assert df["indicator"].iloc[0] == "GOOD"
        assert any("unreadable" in str(w.message) for w in caught)
