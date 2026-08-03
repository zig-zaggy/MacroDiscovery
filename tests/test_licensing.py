"""Tests for the redistribution gate.

This gate is the only thing standing between a restricted source and a public
repository. A licence breach is discovered by the licensor, not by us, so the
gate must fail closed and must never filter silently.
"""

from __future__ import annotations

import pytest

from macrodiscovery.sources.licenses import (
    Redistribution,
    RedistributionBlocked,
    check_publishable,
    license_for,
)


class TestLicenseLookup:
    def test_worldbank_is_publishable(self) -> None:
        lic = license_for("worldbank")
        assert lic.redistribution is Redistribution.PERMITTED
        assert lic.publishable
        assert "CC BY" in lic.name

    def test_unknown_source_defaults_to_blocked(self) -> None:
        """Fail closed: adding a connector must not silently add a permission."""
        lic = license_for("some_source_added_next_week")
        assert lic.redistribution is Redistribution.UNREVIEWED
        assert not lic.publishable

    @pytest.mark.parametrize("source", ["comtrade", "ihme"])
    def test_restricted_sources_are_not_publishable(self, source: str) -> None:
        assert not license_for(source).publishable

    def test_unreviewed_compilers_are_not_publishable(self) -> None:
        """OWID and FRED compile upstream sources with their own terms, so
        neither carries a blanket permission of its own."""
        assert not license_for("owid").publishable
        assert not license_for("fred").publishable


class TestGate:
    def test_permits_open_sources(self) -> None:
        licenses = check_publishable({"worldbank", "pwt"})
        assert len(licenses) == 2
        assert all(x.publishable for x in licenses)

    def test_blocks_restricted_source(self) -> None:
        with pytest.raises(RedistributionBlocked, match="comtrade"):
            check_publishable({"comtrade"})

    def test_blocks_mixed_set_rather_than_filtering(self) -> None:
        """An export that quietly dropped the restricted source would produce
        an incomplete dataset that looks complete -- worse than refusing."""
        with pytest.raises(RedistributionBlocked, match="ihme"):
            check_publishable({"worldbank", "ihme"})

    def test_error_names_the_offender_and_the_fix(self) -> None:
        with pytest.raises(RedistributionBlocked) as exc:
            check_publishable({"comtrade"})
        message = str(exc.value)
        assert "comtrade" in message
        assert "licenses" in message  # points at where to record a review


class TestExportGate:
    def test_export_refuses_restricted_data(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        """The gate must be wired into export, not merely available."""
        from datetime import UTC, datetime

        from macrodiscovery.graph.export import export_dataset
        from macrodiscovery.graph.store import ObservationStore
        from macrodiscovery.registry.entities import EntityRegistry
        from macrodiscovery.registry.indicators import IndicatorRegistry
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
        store.write(
            [
                Observation(
                    entity=EntityId("BRA"),
                    indicator=IndicatorId("X"),
                    period=Period.annual(2020),
                    value=1.0,
                    unit=Unit("currency", "USD"),
                    provenance=Provenance(
                        source=SourceId("ihme"),  # restricted
                        source_series="X",
                        retrieved_at=datetime(2026, 1, 1, tzinfo=UTC),
                        request_fingerprint="f",
                        raw_cache_ref="ihme/f",
                    ),
                )
            ]
        )
        with pytest.raises(RedistributionBlocked):
            export_dataset(
                store, IndicatorRegistry.seeded(), EntityRegistry(), tmp_path / "out"
            )
