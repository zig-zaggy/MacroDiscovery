"""Observation storage: partitioned Parquet with a content-addressed version.

Columnar storage rather than a graph database (ADR-0001): the dominant early
access pattern is bulk panel extraction, which Parquet serves far better, and a
dataset version is then just a content hash over a set of files.

Provenance is stored alongside every observation rather than in a side table --
that is what makes `dataset_version` a real reproducibility guarantee.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import pandas as pd

from ..types import (
    EntityId,
    Flag,
    Frequency,
    IndicatorId,
    Observation,
    Period,
    Provenance,
    SourceId,
    Transformation,
    Uncertainty,
    UncertaintyKind,
    Unit,
)

COLUMNS = [
    "entity", "indicator", "year", "frequency", "subperiod", "value",
    "unit_dimension", "unit_currency", "unit_scale", "unit_basis",
    "flags", "uncertainty_lower", "uncertainty_upper", "uncertainty_kind",
    "prov_source", "prov_series", "prov_retrieved_at", "prov_fingerprint",
    "prov_cache_ref", "prov_release", "prov_transformations",
]


def _to_row(o: Observation) -> dict[str, object]:
    p = o.provenance
    return {
        "entity": str(o.entity),
        "indicator": str(o.indicator),
        "year": o.period.year,
        "frequency": o.period.frequency.value,
        "subperiod": o.period.subperiod,
        "value": o.value,
        "unit_dimension": o.unit.dimension,
        "unit_currency": o.unit.currency,
        "unit_scale": o.unit.scale,
        "unit_basis": o.unit.basis,
        "flags": ",".join(sorted(f.value for f in o.flags)),
        "uncertainty_lower": o.uncertainty.lower if o.uncertainty else None,
        "uncertainty_upper": o.uncertainty.upper if o.uncertainty else None,
        "uncertainty_kind": o.uncertainty.kind.value if o.uncertainty else None,
        "prov_source": str(p.source),
        "prov_series": p.source_series,
        "prov_retrieved_at": p.retrieved_at.isoformat(),
        "prov_fingerprint": p.request_fingerprint,
        "prov_cache_ref": p.raw_cache_ref,
        "prov_release": p.source_release,
        "prov_transformations": json.dumps(
            [{"kind": t.kind, "detail": t.detail, "at": t.applied_at.isoformat()}
             for t in p.transformations]
        ),
    }


def _from_row(r: pd.Series) -> Observation:
    def _opt(key: str) -> object | None:
        v = r[key]
        return None if v is None or (isinstance(v, float) and v != v) else v

    unc = None
    if _opt("uncertainty_lower") is not None:
        unc = Uncertainty(
            lower=float(r["uncertainty_lower"]),
            upper=float(r["uncertainty_upper"]),
            kind=UncertaintyKind(r["uncertainty_kind"]),
        )
    flags = frozenset(Flag(f) for f in str(r["flags"]).split(",") if f)
    sub = _opt("subperiod")
    return Observation(
        entity=EntityId(r["entity"]),
        indicator=IndicatorId(r["indicator"]),
        period=Period(
            year=int(r["year"]),
            frequency=Frequency(r["frequency"]),
            subperiod=int(sub) if sub is not None else None,
        ),
        value=float(r["value"]),
        unit=Unit(
            dimension=r["unit_dimension"],
            currency=_opt("unit_currency"),  # type: ignore[arg-type]
            scale=float(r["unit_scale"]),
            basis=_opt("unit_basis"),  # type: ignore[arg-type]
        ),
        provenance=Provenance(
            source=SourceId(r["prov_source"]),
            source_series=r["prov_series"],
            retrieved_at=datetime.fromisoformat(r["prov_retrieved_at"]),
            request_fingerprint=r["prov_fingerprint"],
            raw_cache_ref=r["prov_cache_ref"],
            source_release=_opt("prov_release"),  # type: ignore[arg-type]
            transformations=tuple(
                Transformation(
                    kind=t["kind"],
                    detail=t["detail"],
                    applied_at=datetime.fromisoformat(t["at"]),
                )
                for t in json.loads(r["prov_transformations"] or "[]")
            ),
        ),
        flags=flags,
        uncertainty=unc,
    )


@dataclass(frozen=True, slots=True)
class Panel:
    """An entity x period x indicator extract.

    Carries its own missingness map and dataset version rather than hiding
    either -- see `docs/specs/data-model.md` section 6.
    """

    frame: pd.DataFrame  # index: (entity, year); columns: indicators
    dataset_version: str
    indicators: tuple[IndicatorId, ...]
    entities: tuple[EntityId, ...]
    dropped: dict[str, int]

    @property
    def missingness(self) -> pd.Series:
        """Fraction missing per indicator."""
        return self.frame.isna().mean().sort_values(ascending=False)

    def balanced(self, *, min_coverage: float = 1.0) -> Panel:
        """Drop entities below a coverage threshold.

        Records what it dropped: listwise deletion across many indicators can
        silently reduce a 190-country panel to a dozen rich ones, and any result
        from that panel is about rich countries, not about economies.
        """
        coverage = self.frame.notna().groupby(level="entity").mean().mean(axis=1)
        keep = coverage[coverage >= min_coverage].index
        dropped = len(coverage) - len(keep)
        sub = self.frame[self.frame.index.get_level_values("entity").isin(keep)]
        return Panel(
            frame=sub,
            dataset_version=self.dataset_version,
            indicators=self.indicators,
            entities=tuple(EntityId(e) for e in keep),
            dropped={**self.dropped, f"balanced_min_coverage_{min_coverage}": dropped},
        )


class ObservationStore:
    """Parquet-backed observation store, partitioned by indicator."""

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, indicator: str) -> Path:
        return self.root / f"indicator={indicator}" / "data.parquet"

    def write(self, observations: Iterable[Observation]) -> dict[str, int]:
        """Write observations, grouped by indicator. Returns counts written."""
        rows: dict[str, list[dict[str, object]]] = {}
        for o in observations:
            rows.setdefault(str(o.indicator), []).append(_to_row(o))

        counts: dict[str, int] = {}
        for indicator, items in rows.items():
            path = self._path(indicator)
            path.parent.mkdir(parents=True, exist_ok=True)
            df = pd.DataFrame(items, columns=COLUMNS)
            if path.exists():
                existing = pd.read_parquet(path)
                df = pd.concat([existing, df], ignore_index=True)
                # Same entity/period/source is a re-fetch, not a new fact. Keep
                # the latest retrieval; corrections arrive as new provenance.
                df = df.drop_duplicates(
                    subset=["entity", "indicator", "year", "frequency", "subperiod",
                            "prov_source"],
                    keep="last",
                )
            df.to_parquet(path, index=False)
            counts[indicator] = len(items)
        return counts

    def indicators(self) -> list[str]:
        return sorted(
            p.name.split("=", 1)[1]
            for p in self.root.glob("indicator=*")
            if p.is_dir()
        )

    def read(
        self,
        indicators: Sequence[str] | None = None,
        *,
        entities: Sequence[str] | None = None,
        start: int | None = None,
        end: int | None = None,
    ) -> pd.DataFrame:
        wanted = list(indicators) if indicators else self.indicators()
        frames = []
        for ind in wanted:
            path = self._path(ind)
            if path.exists():
                frames.append(pd.read_parquet(path))
        if not frames:
            return pd.DataFrame(columns=COLUMNS)
        df = pd.concat(frames, ignore_index=True)
        if entities:
            df = df[df["entity"].isin(list(entities))]
        if start is not None:
            df = df[df["year"] >= start]
        if end is not None:
            df = df[df["year"] <= end]
        return df

    def observations(self, **kw: object) -> list[Observation]:
        """Read back as Observation objects, provenance intact."""
        df = self.read(**kw)  # type: ignore[arg-type]
        return [_from_row(r) for _, r in df.iterrows()]

    def panel(
        self,
        indicators: Sequence[str],
        *,
        entities: Sequence[str] | None = None,
        start: int | None = None,
        end: int | None = None,
    ) -> Panel:
        """Extract an entity x year x indicator panel."""
        df = self.read(indicators, entities=entities, start=start, end=end)
        dropped: dict[str, int] = {}
        if df.empty:
            return Panel(
                frame=pd.DataFrame(),
                dataset_version=self.dataset_version(),
                indicators=tuple(IndicatorId(i) for i in indicators),
                entities=(),
                dropped=dropped,
            )
        wide = df.pivot_table(
            index=["entity", "year"], columns="indicator", values="value", aggfunc="first"
        )
        for ind in indicators:
            if ind not in wide.columns:
                wide[ind] = pd.NA
                dropped[f"absent_{ind}"] = 1
        wide = wide[list(indicators)]
        return Panel(
            frame=wide,
            dataset_version=self.dataset_version(),
            indicators=tuple(IndicatorId(i) for i in indicators),
            entities=tuple(
                EntityId(e) for e in sorted(set(wide.index.get_level_values("entity")))
            ),
            dropped=dropped,
        )

    def dataset_version(self) -> str:
        """Content hash over all stored files.

        This is what makes a result reproducible: re-running against the same
        hash guarantees the same input.
        """
        h = hashlib.sha256()
        for path in sorted(self.root.rglob("*.parquet")):
            h.update(path.relative_to(self.root).as_posix().encode())
            h.update(hashlib.sha256(path.read_bytes()).digest())
        return h.hexdigest()[:16]

    def stats(self) -> dict[str, object]:
        df = self.read()
        if df.empty:
            return {"observations": 0, "indicators": 0, "entities": 0}
        return {
            "observations": len(df),
            "indicators": df["indicator"].nunique(),
            "entities": df["entity"].nunique(),
            "year_min": int(df["year"].min()),
            "year_max": int(df["year"].max()),
            "dataset_version": self.dataset_version(),
        }
