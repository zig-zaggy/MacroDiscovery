# MacroDiscovery dataset

Harmonized country-year macroeconomic observations with explicit units, curation status, and complete source provenance.

**Dataset version:** `274695421dbc55ef`
**Generated:** 2026-08-03T01:31:23.146262+00:00

## Contents

| File | Description |
| --- | --- |
| `observations.csv.gz` | Tidy: one row per measurement, with unit and source |
| `panel.csv.gz` | Wide: entity x year x indicator |
| `indicators.csv` | Indicator registry: units, dimensions, aggregation rules, identities |
| `entities.csv` | Country and aggregate registry |
| `datapackage.json` | Machine-readable manifest |

## Scale

64,787 observations · 11 indicators · 215 entities · 1990–2023

## Why the metadata matters

Each indicator carries a `unit_dimension` and an `aggregation_rule`. These are not decoration:

- **Dimension** makes unit errors detectable. Adding a currency amount to a percentage is dimensionally incoherent, and can be rejected mechanically rather than discovered in a result.
- **Aggregation rule** says how a series combines across time. Flows sum, stocks take an endpoint or average, rates take a weighted average. Summing a stock or averaging a flow produces a plausible-looking number that is simply wrong.
- **Curation status** distinguishes indicators whose metadata was verified from those carrying only what the source supplied. Only curated indicators appear here by default.

## Caveats

- Aggregate entities (EU, World, income groups) are excluded from country-level files by default.
- Coverage is unbalanced across countries and years. Requiring complete coverage on several indicators can reduce the panel to a small, unrepresentative subset -- check missingness before listwise deletion.
- Values are as published by the source at the recorded release; macroeconomic data is revised, so results may differ against a later vintage.

## Attribution

- World Bank World Development Indicators, CC BY 4.0 ([CC BY 4.0](https://datacatalog.worldbank.org/public-licenses))

This dataset is derived from the sources above. Please cite them, not only this repackaging.

## Regenerating

```
macrodiscovery ingest && macrodiscovery curate && macrodiscovery export
```
