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
import os
import warnings
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import date, datetime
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
    "prov_cache_ref", "prov_release", "prov_transformations", "released_at",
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
        "released_at": o.released_at.isoformat() if o.released_at else None,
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
        released_at=(
            date.fromisoformat(str(_opt("released_at")))
            if _opt("released_at") is not None
            else None
        ),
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

    def write(
        self, observations: Iterable[Observation], *, overwrite: bool = False
    ) -> dict[str, int]:
        """Write observations, grouped by indicator. Returns counts written.

        `overwrite` skips the read-merge-dedupe cycle. Safe when the caller
        knows it holds the complete set for an indicator -- a full re-ingest of
        one series -- and much faster, since merging dominates a bulk sweep.
        """
        rows: dict[str, list[dict[str, object]]] = {}
        for o in observations:
            rows.setdefault(str(o.indicator), []).append(_to_row(o))

        counts: dict[str, int] = {}
        for indicator, items in rows.items():
            path = self._path(indicator)
            path.parent.mkdir(parents=True, exist_ok=True)
            df = pd.DataFrame(items, columns=COLUMNS)
            if path.exists() and not overwrite:
                existing = pd.read_parquet(path)
                df = pd.concat([existing, df], ignore_index=True)
                # Same entity/period/source is a re-fetch, not a new fact. Keep
                # the latest retrieval; corrections arrive as new provenance.
                df = df.drop_duplicates(
                    subset=["entity", "indicator", "year", "frequency", "subperiod",
                            "prov_source"],
                    keep="last",
                )
            # Write to a temporary file and replace atomically. A direct write
            # leaves a half-written Parquet on disk if the process dies or if
            # two runs touch the same indicator, and a truncated Parquet is not
            # merely incomplete -- it is unreadable, taking the whole series
            # with it. os.replace is atomic on both POSIX and Windows.
            tmp = path.with_suffix(f".tmp{os.getpid()}")
            try:
                df.to_parquet(tmp, index=False)
                os.replace(tmp, path)
            finally:
                if tmp.exists():
                    tmp.unlink()
            counts[indicator] = len(items)
        return counts

    def indicators(self) -> list[str]:
        return sorted(
            p.name.split("=", 1)[1]
            for p in self.root.glob("indicator=*")
            if p.is_dir()
        )

    def coverage(
        self,
        indicators: Sequence[str] | None = None,
        *,
        start: int | None = None,
        end: int | None = None,
        with_variation: bool = False,
    ) -> pd.DataFrame:
        """Entity and year counts per indicator, cheaply.

        Reads only the entity/year columns (plus values when
        `with_variation`), so ranking hundreds of indicators does not load
        provenance. Columns: indicator, entities, years, rows, and optionally
        `variation` -- the median across entities of the within-entity
        standard deviation of year-over-year fractional changes. Near zero
        means the series barely moves (land area, definitional constants):
        an autoregressive term explains such a series almost entirely, and
        anything "discovered" on top of it is a refinement of persistence.
        Damaged partitions are skipped, as `read` skips them.
        """
        wanted = list(indicators) if indicators else self.indicators()
        columns = ["entity", "year", "frequency"] + (
            ["value"] if with_variation else []
        )
        rows = []
        for ind in wanted:
            path = self._path(ind)
            if not path.exists():
                continue
            try:
                df = pd.read_parquet(path, columns=columns)
            except Exception:  # noqa: BLE001 - damaged partition; read() warns too
                continue
            df = df[df["frequency"] == "A"]
            if start is not None:
                df = df[df["year"] >= start]
            if end is not None:
                df = df[df["year"] <= end]
            if df.empty:
                continue
            row: dict[str, object] = {
                "indicator": ind,
                "entities": int(df["entity"].nunique()),
                "years": int(df["year"].nunique()),
                "rows": len(df),
            }
            if with_variation:
                ordered = df.sort_values("year")
                per_entity = (
                    ordered.groupby("entity")["value"]
                    .apply(lambda s: float(s.pct_change().std()) if len(s) > 2
                           else float("nan"))
                )
                row["variation"] = float(per_entity.median())
                # Median |Spearman rho| of value against year: how
                # monotonically the series moves through the window in a
                # typical country. Decisions that depend on trending-ness
                # (growth-mode transforms) read this measurement rather than
                # the stationarity label, because labels have been caught
                # calling electricity access "stationary".
                trends = (
                    ordered.groupby("entity")
                    .apply(lambda g: abs(float(
                        g["value"].corr(g["year"], method="spearman")
                    )) if len(g) >= 10 and g["value"].nunique() > 2 else float("nan"),
                    include_groups=False)
                    .dropna()
                )
                row["trend"] = float(trends.median()) if len(trends) else float("nan")
            rows.append(row)
        out_columns = ["indicator", "entities", "years", "rows"] + (
            ["variation", "trend"] if with_variation else []
        )
        return pd.DataFrame(rows, columns=out_columns)

    def read(
        self,
        indicators: Sequence[str] | None = None,
        *,
        entities: Sequence[str] | None = None,
        start: int | None = None,
        end: int | None = None,
        as_of: date | None = None,
    ) -> pd.DataFrame:
        """Read observations, optionally restricted to what was knowable at a date.

        `as_of` is the guard against lookahead bias. See `as_of_panel`.
        """
        wanted = list(indicators) if indicators else self.indicators()
        frames = []
        damaged: list[str] = []
        for ind in wanted:
            path = self._path(ind)
            if not path.exists():
                continue
            try:
                frames.append(pd.read_parquet(path))
            except Exception:  # noqa: BLE001 - a corrupt file must not hide the rest
                # One unreadable file should not take down every query. Warn
                # loudly rather than failing silently: the data is missing
                # either way, and a silent skip would make an incomplete panel
                # look complete.
                damaged.append(ind)
        if damaged:
            warnings.warn(
                f"{len(damaged)} unreadable parquet file(s) skipped: "
                f"{', '.join(damaged[:5])}"
                f"{' ...' if len(damaged) > 5 else ''}. "
                f"Re-ingest these indicators to repair.",
                RuntimeWarning,
                stacklevel=2,
            )
        if not frames:
            return pd.DataFrame(columns=COLUMNS)
        df = pd.concat(frames, ignore_index=True)
        # Files written before a column existed simply lack it. Backfilling as
        # null keeps older stores readable, and null is the correct value: we
        # genuinely do not know when those observations were released, and
        # `as_of` treats unknown as not-knowable.
        for col in COLUMNS:
            if col not in df.columns:
                df[col] = None
        if entities:
            df = df[df["entity"].isin(list(entities))]
        if start is not None:
            df = df[df["year"] >= start]
        if end is not None:
            df = df[df["year"] <= end]
        if as_of is not None:
            # Rows with no known release date are excluded, not assumed
            # available. Failing closed is the point: assuming availability is
            # exactly the optimistic error that produces flattering backtests.
            released = pd.to_datetime(df["released_at"], errors="coerce")
            cutoff = pd.Timestamp(as_of)
            df = df[released.notna() & (released <= cutoff)]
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

    def as_of_panel(
        self,
        indicators: Sequence[str],
        as_of: date,
        *,
        entities: Sequence[str] | None = None,
        start: int | None = None,
        end: int | None = None,
    ) -> Panel:
        """A panel containing only what had been published by `as_of`.

        This is what makes a predictive model honest. Macro series are revised,
        often substantially, so a panel built from current data encodes
        information that did not exist at the time being modelled. A backtest
        on such a panel scores well and means nothing, and the failure is
        invisible -- nothing errors, the numbers simply contain the future.

        Note this returns the *currently stored* value of each observation
        released by `as_of`, not the value as first published. True vintage
        reconstruction needs per-release history (FRED/ALFRED provides it);
        this is the honest approximation available from sources that publish
        only a release date.
        """
        df = self.read(indicators, entities=entities, start=start, end=end, as_of=as_of)
        dropped: dict[str, int] = {"excluded_unreleased_at_as_of": 0}
        full = self.read(indicators, entities=entities, start=start, end=end)
        dropped["excluded_unreleased_at_as_of"] = len(full) - len(df)

        # A vintage source stores every revision, so one period can survive the
        # as_of filter several times. The value a forecaster actually saw is
        # the LATEST one published by then -- taking any other is as wrong as
        # ignoring vintages altogether.
        if not df.empty:
            before = len(df)
            df = df.sort_values("released_at").drop_duplicates(
                subset=["entity", "indicator", "year", "frequency", "subperiod"],
                keep="last",
            )
            superseded = before - len(df)
            if superseded:
                dropped["superseded_revisions"] = superseded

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
