"""Export data products for redistribution.

Produces compact, documented artefacts that can live in the repository: a tidy
observation table, a wide country-year panel, the indicator and entity
registries, and a datapackage manifest recording provenance and licensing.

Every export passes the licence gate in `sources.licenses` first.

By default (`exclude_restricted=True`) non-redistributable sources are dropped
and named in the manifest, so a consumer can see the dataset is a licensed
subset rather than everything we hold. With `exclude_restricted=False` the gate
raises instead -- useful when the caller believes everything should be
publishable and wants to be told otherwise. What never happens is a silent
drop: an export that quietly removed a source would produce an incomplete
dataset that looks complete.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from ..registry.entities import EntityRegistry
from ..registry.indicators import IndicatorRegistry
from ..sources.licenses import check_publishable
from ..types import SourceId
from .store import ObservationStore


@dataclass
class ExportReport:
    path: Path
    observations: int
    indicators: int
    entities: int
    dataset_version: str
    files: list[str]
    excluded_sources: list[str]

    def summary(self) -> str:
        return (
            f"{self.observations:,} observations, {self.indicators} indicators, "
            f"{self.entities} entities -> {self.path} "
            f"({len(self.files)} files, version {self.dataset_version})"
        )


def export_dataset(
    store: ObservationStore,
    indicators: IndicatorRegistry,
    entities: EntityRegistry,
    out_dir: Path | str,
    *,
    curated_only: bool = True,
    compress: bool = True,
    exclude_restricted: bool = True,
) -> ExportReport:
    """Write a redistributable dataset.

    `curated_only` defaults to True: publishing indicators whose units and
    aggregation rules are unverified would ship metadata we do not stand
    behind, and a consumer cannot tell the difference from the file alone.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    df = store.read()
    if df.empty:
        raise ValueError("nothing to export -- the store is empty")

    used_sources: set[SourceId] = {SourceId(s) for s in df["prov_source"].unique()}

    if exclude_restricted:
        # Drop non-redistributable sources deliberately and loudly. This is not
        # the silent filtering ADR-0008 rejects: the caller asked for it, and
        # the exclusion is recorded in the manifest so a consumer can see that
        # the dataset is a licensed subset rather than everything we hold.
        from ..sources.licenses import license_for

        blocked = {s for s in used_sources if not license_for(s).publishable}
        if blocked:
            df = df[~df["prov_source"].isin({str(s) for s in blocked})]
            used_sources -= blocked
            if df.empty:
                # Nothing publishable remains. Report it as the licensing
                # problem it is, so the message names the offending sources
                # and where to record a review.
                check_publishable(blocked)
        excluded_sources = sorted(str(s) for s in blocked)
    else:
        excluded_sources = []

    licenses = check_publishable(used_sources)  # Raises if any is still restricted.

    if curated_only:
        searchable = {str(i.id) for i in indicators.searchable()}
        df = df[df["indicator"].isin(searchable)]
        if df.empty:
            raise ValueError("no curated indicators in the store")

    files: list[str] = []
    ext = ".csv.gz" if compress else ".csv"
    comp = "gzip" if compress else None

    # 1. Tidy observations: one row per measurement, with provenance.
    # released_at ships with the data: without it a consumer cannot do
    # point-in-time analysis, and would have to assume every value was always
    # available -- the assumption that produces flattering, wrong backtests.
    tidy = df[
        ["entity", "indicator", "year", "value", "unit_dimension", "unit_currency",
         "unit_scale", "unit_basis", "flags", "released_at", "prov_source",
         "prov_series", "prov_release"]
    ].sort_values(["indicator", "entity", "year"])
    tidy.to_csv(out / f"observations{ext}", index=False, compression=comp)
    files.append(f"observations{ext}")

    # 2. Wide country-year panel: the shape most analysis actually wants.
    panel = df.pivot_table(
        index=["entity", "year"], columns="indicator", values="value", aggfunc="first"
    ).reset_index()
    panel.to_csv(out / f"panel{ext}", index=False, compression=comp)
    files.append(f"panel{ext}")

    # 3. Registries: the semantics that make the numbers interpretable.
    ind_rows = [
        {
            "id": str(i.id),
            "label": i.label,
            "layer": i.layer.name,
            "curation": i.curation.value,
            "unit_dimension": i.unit.dimension if i.unit else None,
            "unit_currency": i.unit.currency if i.unit else None,
            "unit_scale": i.unit.scale if i.unit else None,
            "unit_basis": i.unit.basis if i.unit else None,
            "aggregation_rule": i.aggregation_rule.value if i.aggregation_rule else None,
            "stationarity_prior": i.stationarity_prior.value,
            "derived_from": ";".join(i.derived_from),
            "identities": " | ".join(x.expression for x in i.identities),
        }
        for i in indicators
        if not curated_only or i.searchable
    ]
    pd.DataFrame(ind_rows).to_csv(out / "indicators.csv", index=False)
    files.append("indicators.csv")

    ent_rows = [
        {
            "id": str(e.id),
            "name": e.name,
            "kind": e.kind.value,
            "iso2": e.iso2,
            "region": e.region,
            "income_group": e.income_group,
        }
        for e in entities
    ]
    pd.DataFrame(ent_rows).to_csv(out / "entities.csv", index=False)
    files.append("entities.csv")

    # 4. Manifest: provenance, licensing, and how to regenerate.
    version = store.dataset_version()
    manifest = {
        "name": "macrodiscovery-wdi",
        "title": "MacroDiscovery harmonized macroeconomic dataset",
        "description": (
            "Harmonized country-year macroeconomic observations with explicit "
            "units, curation status, and source provenance. Curated indicators "
            "carry verified dimension and aggregation metadata."
        ),
        "dataset_version": version,
        "generated_at": datetime.now(UTC).isoformat(),
        "curated_only": curated_only,
        "excluded_sources": [
            {
                "id": sid,
                "reason": "not redistributable under its licence; see "
                "docs/adr/0008-publishing-data-products.md",
            }
            for sid in excluded_sources
        ],
        "counts": {
            "observations": int(len(df)),
            "indicators": int(df["indicator"].nunique()),
            "entities": int(df["entity"].nunique()),
            "year_min": int(df["year"].min()),
            "year_max": int(df["year"].max()),
        },
        "sources": [
            {
                "id": str(x.source),
                "license": x.name,
                "license_url": x.url,
                "attribution": x.attribution,
                "redistribution": x.redistribution.value,
            }
            for x in licenses
        ],
        "resources": files,
        "regenerate": "macrodiscovery ingest && macrodiscovery curate && macrodiscovery export",
        "caveats": [
            "`released_at` is when a value was published, distinct from the "
            "period it measures. For point-in-time analysis, filter to "
            "released_at <= your as-of date; using every row regardless "
            "gives a model information that did not exist at the time.",
            "World Bank publishes one database-wide release date rather than "
            "per-observation vintages, so released_at is a conservative upper "
            "bound: the value was knowable by then, possibly earlier.",
            "Aggregate entities (EU, World, income groups) are excluded from "
            "country-level files by default.",
            "Coverage is unbalanced across countries and years. Requiring "
            "complete coverage on several indicators can reduce the panel to a "
            "small, unrepresentative subset -- check missingness before "
            "listwise deletion.",
            "Values are as published by the source at the recorded release; "
            "macroeconomic data is revised, so results may differ against a "
            "later vintage.",
        ],
    }
    (out / "datapackage.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    files.append("datapackage.json")

    _write_readme(out, manifest)
    files.append("README.md")

    return ExportReport(
        path=out,
        observations=len(df),
        indicators=int(df["indicator"].nunique()),
        entities=int(df["entity"].nunique()),
        dataset_version=version,
        files=files,
        excluded_sources=excluded_sources,
    )


def _write_readme(out: Path, manifest: dict[str, object]) -> None:
    counts = manifest["counts"]  # type: ignore[index]
    sources = manifest["sources"]  # type: ignore[index]
    attributions = "\n".join(
        f"- {s['attribution']} ([{s['license']}]({s['license_url']}))"  # type: ignore[index]
        for s in sources  # type: ignore[union-attr]
    )
    caveats = "\n".join(f"- {c}" for c in manifest["caveats"])  # type: ignore[union-attr,index]

    text = f"""# MacroDiscovery dataset

Harmonized country-year macroeconomic observations with explicit units, curation status, and complete source provenance.

**Dataset version:** `{manifest["dataset_version"]}`
**Generated:** {manifest["generated_at"]}

## Contents

| File | Description |
| --- | --- |
| `observations.csv.gz` | Tidy: one row per measurement, with unit and source |
| `panel.csv.gz` | Wide: entity x year x indicator |
| `indicators.csv` | Indicator registry: units, dimensions, aggregation rules, identities |
| `entities.csv` | Country and aggregate registry |
| `datapackage.json` | Machine-readable manifest |

## Scale

{counts["observations"]:,} observations · {counts["indicators"]} indicators · {counts["entities"]} entities · {counts["year_min"]}–{counts["year_max"]}

## Why the metadata matters

Each indicator carries a `unit_dimension` and an `aggregation_rule`. These are not decoration:

- **Dimension** makes unit errors detectable. Adding a currency amount to a percentage is dimensionally incoherent, and can be rejected mechanically rather than discovered in a result.
- **Aggregation rule** says how a series combines across time. Flows sum, stocks take an endpoint or average, rates take a weighted average. Summing a stock or averaging a flow produces a plausible-looking number that is simply wrong.
- **Curation status** distinguishes indicators whose metadata was verified from those carrying only what the source supplied. Only curated indicators appear here by default.

## Caveats

{caveats}

## Attribution

{attributions}

This dataset is derived from the sources above. Please cite them, not only this repackaging.

## Regenerating

```
{manifest["regenerate"]}
```
"""
    (out / "README.md").write_text(text, encoding="utf-8")
