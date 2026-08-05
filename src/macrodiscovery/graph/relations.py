"""Storage for relations: the edges that make the graph a graph.

Parallel to `ObservationStore` and deliberately separate. A unary fact and a
binary fact have different shapes -- relations need direction, a reporting
side, and an optional commodity dimension -- and folding both into one store
would make every unary query pay for machinery it does not use.

Partitioned by kind and year because bilateral data is large: trade at
commodity detail is orders of magnitude beyond the observation store.

See `docs/specs/master-schema.md` section 2.1.
"""

from __future__ import annotations

import hashlib
import json
import os
import warnings
from collections.abc import Iterable, Sequence
from datetime import date, datetime
from pathlib import Path

import pandas as pd

from ..types import (
    CommodityId,
    EntityId,
    Flag,
    Frequency,
    Period,
    Provenance,
    Relation,
    RelationKind,
    SourceId,
    Transformation,
    Unit,
)

COLUMNS = [
    "source", "target", "kind", "year", "frequency", "subperiod", "value",
    "commodity", "unit_dimension", "unit_currency", "unit_scale", "unit_basis",
    "flags", "reported_by", "released_at",
    "prov_source", "prov_series", "prov_retrieved_at", "prov_fingerprint",
    "prov_cache_ref", "prov_release", "prov_transformations",
]


def _to_row(r: Relation) -> dict[str, object]:
    p = r.provenance
    return {
        "source": str(r.source),
        "target": str(r.target),
        "kind": r.kind.value,
        "year": r.period.year,
        "frequency": r.period.frequency.value,
        "subperiod": r.period.subperiod,
        "value": r.value,
        "commodity": str(r.commodity) if r.commodity else None,
        "unit_dimension": r.unit.dimension,
        "unit_currency": r.unit.currency,
        "unit_scale": r.unit.scale,
        "unit_basis": r.unit.basis,
        "flags": ",".join(sorted(f.value for f in r.flags)),
        "reported_by": str(r.reported_by) if r.reported_by else None,
        "released_at": r.released_at.isoformat() if r.released_at else None,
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


def _from_row(r: pd.Series) -> Relation:
    def _opt(key: str) -> object | None:
        v = r[key]
        return None if v is None or (isinstance(v, float) and v != v) else v

    sub = _opt("subperiod")
    return Relation(
        source=EntityId(r["source"]),
        target=EntityId(r["target"]),
        kind=RelationKind(r["kind"]),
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
                Transformation(t["kind"], t["detail"], datetime.fromisoformat(t["at"]))
                for t in json.loads(r["prov_transformations"] or "[]")
            ),
        ),
        commodity=CommodityId(str(_opt("commodity"))) if _opt("commodity") else None,
        flags=frozenset(Flag(f) for f in str(r["flags"]).split(",") if f),
        released_at=(
            date.fromisoformat(str(_opt("released_at")))
            if _opt("released_at") is not None else None
        ),
        reported_by=EntityId(str(_opt("reported_by"))) if _opt("reported_by") else None,
    )


class RelationStore:
    """Parquet-backed relation store, partitioned by kind and year."""

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, kind: str, year: int) -> Path:
        return self.root / f"kind={kind}" / f"year={year}" / "data.parquet"

    def write(self, relations: Iterable[Relation], *, overwrite: bool = False) -> int:
        """Write relations, grouped by kind and year."""
        buckets: dict[tuple[str, int], list[dict[str, object]]] = {}
        for rel in relations:
            buckets.setdefault((rel.kind.value, rel.period.year), []).append(_to_row(rel))

        total = 0
        for (kind, year), rows in buckets.items():
            path = self._path(kind, year)
            path.parent.mkdir(parents=True, exist_ok=True)
            df = pd.DataFrame(rows, columns=COLUMNS)
            if path.exists() and not overwrite:
                df = pd.concat([pd.read_parquet(path), df], ignore_index=True)
                # A pair reported by the same side for the same period is a
                # re-fetch. Both reporting sides are kept: the discrepancy
                # between them is a signal, not a duplicate.
                df = df.drop_duplicates(
                    subset=["source", "target", "kind", "year", "frequency",
                            "subperiod", "commodity", "reported_by", "prov_source"],
                    keep="last",
                )
            # Atomic: a truncated Parquet is unreadable, taking the whole
            # partition with it.
            tmp = path.with_suffix(f".tmp{os.getpid()}")
            try:
                df.to_parquet(tmp, index=False)
                os.replace(tmp, path)
            finally:
                if tmp.exists():
                    tmp.unlink()
            total += len(rows)
        return total

    def kinds(self) -> list[str]:
        return sorted(
            p.name.split("=", 1)[1] for p in self.root.glob("kind=*") if p.is_dir()
        )

    def read(
        self,
        kinds: Sequence[str] | None = None,
        *,
        entities: Sequence[str] | None = None,
        start: int | None = None,
        end: int | None = None,
        as_of: date | None = None,
    ) -> pd.DataFrame:
        wanted = list(kinds) if kinds else self.kinds()
        frames, damaged = [], []
        for kind in wanted:
            for path in sorted((self.root / f"kind={kind}").glob("year=*/data.parquet")):
                year = int(path.parent.name.split("=", 1)[1])
                if start is not None and year < start:
                    continue
                if end is not None and year > end:
                    continue
                try:
                    frames.append(pd.read_parquet(path))
                except Exception:  # noqa: BLE001
                    damaged.append(f"{kind}/{year}")
        if damaged:
            warnings.warn(
                f"{len(damaged)} unreadable relation partition(s) skipped: "
                f"{', '.join(damaged[:5])}. Re-ingest to repair.",
                RuntimeWarning, stacklevel=2,
            )
        if not frames:
            return pd.DataFrame(columns=COLUMNS)

        df = pd.concat(frames, ignore_index=True)
        for col in COLUMNS:
            if col not in df.columns:
                df[col] = None
        if entities:
            keep = set(entities)
            df = df[df["source"].isin(keep) | df["target"].isin(keep)]
        if as_of is not None:
            released = pd.to_datetime(df["released_at"], errors="coerce")
            df = df[released.notna() & (released <= pd.Timestamp(as_of))]
        return df

    def relations(self, **kw: object) -> list[Relation]:
        df = self.read(**kw)  # type: ignore[arg-type]
        return [_from_row(r) for _, r in df.iterrows()]

    def ingested(self, kind: str) -> set[tuple[str, int, str]]:
        """Which (reporter, year, source_series) combinations are already stored.

        Reads only the columns needed rather than materialising every relation:
        a resumable sweep asks this before each request, and loading millions of
        rows to answer it would cost more than the fetch it avoids.
        """
        done: set[tuple[str, int, str]] = set()
        for path in sorted((self.root / f"kind={kind}").glob("year=*/data.parquet")):
            try:
                df = pd.read_parquet(path, columns=["reported_by", "year", "prov_series"])
            except Exception:  # noqa: BLE001 - a damaged partition is re-fetched
                continue
            for reporter, year, series in df.itertuples(index=False):
                if reporter:
                    done.add((str(reporter), int(year), str(series)))
        return done

    # -- network views ---------------------------------------------------

    def adjacency(
        self,
        kind: str,
        year: int,
        *,
        commodity: str | None = None,
        reconcile: str = "reporter",
    ) -> pd.DataFrame:
        """A source x target matrix for one kind and year.

        `reconcile` decides what to do when both sides report a flow:

        * ``reporter`` -- keep each reporter's own figure (no reconciliation).
        * ``max`` -- take the larger, the usual convention for trade, where
          under-reporting is more common than over-reporting.
        * ``mean`` -- average the two.

        There is no default that hides the choice, because the discrepancy
        between reporting sides is itself informative.
        """
        df = self.read([kind], start=year, end=year)
        if df.empty:
            return pd.DataFrame()
        if commodity is not None:
            df = df[df["commodity"] == commodity]
        elif df["commodity"].notna().any():
            df = df[df["commodity"].isna()]  # totals only, never summing across detail

        if reconcile == "reporter":
            # When both sides report the same flow, prefer the figure the
            # SOURCE reported -- the exporter's own account of its export.
            # A bare .last() made the choice by partition read order, which
            # is arbitrary and unstable across re-ingests.
            own = (df["reported_by"] == df["source"]).fillna(False)
            ordered = df.assign(_own=own).sort_values("_own", kind="stable")
            grouped = ordered.groupby(["source", "target"])["value"].last()
        elif reconcile == "max":
            grouped = df.groupby(["source", "target"])["value"].max()
        elif reconcile == "mean":
            grouped = df.groupby(["source", "target"])["value"].mean()
        else:
            raise ValueError(f"unknown reconcile mode {reconcile!r}")
        return grouped.unstack(fill_value=0.0)

    def reporting_discrepancy(self, kind: str, year: int) -> pd.DataFrame:
        """Where the two reporting sides disagree, and by how much.

        Not a data-quality nuisance: the gap tracks smuggling, transfer
        pricing and statistical capacity, and it is worth analysing directly.
        """
        df = self.read([kind], start=year, end=year)
        if df.empty or df["reported_by"].isna().all():
            return pd.DataFrame()
        rows = []
        for (src, tgt), grp in df.groupby(["source", "target"]):
            by_reporter = grp.groupby("reported_by")["value"].last()
            if len(by_reporter) < 2:
                continue
            lo, hi = float(by_reporter.min()), float(by_reporter.max())
            rows.append({
                "source": src, "target": tgt, "low": lo, "high": hi,
                "ratio": hi / lo if lo > 0 else float("inf"),
            })
        if not rows:
            # No pair has two reporters -- usually because only one flow
            # direction was ingested. An empty frame with the right columns
            # beats a KeyError from sorting nothing.
            return pd.DataFrame(columns=["source", "target", "low", "high", "ratio"])
        return pd.DataFrame(rows).sort_values("ratio", ascending=False)

    def stats(self) -> dict[str, object]:
        df = self.read()
        if df.empty:
            return {"relations": 0, "kinds": 0, "entities": 0}
        return {
            "relations": len(df),
            "kinds": int(df["kind"].nunique()),
            "entities": int(pd.concat([df["source"], df["target"]]).nunique()),
            "year_min": int(df["year"].min()),
            "year_max": int(df["year"].max()),
        }

    def dataset_version(self) -> str:
        h = hashlib.sha256()
        for path in sorted(self.root.rglob("*.parquet")):
            h.update(path.relative_to(self.root).as_posix().encode())
            h.update(hashlib.sha256(path.read_bytes()).digest())
        return h.hexdigest()[:16]
