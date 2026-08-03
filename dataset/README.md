# MacroDiscovery dataset

Harmonized country-year macroeconomic observations with explicit units, curation status, and complete source provenance.

**Dataset version:** `3bcef7962454c8bd`
**Generated:** 2026-08-03T19:30:49.746401+00:00

## Contents

| File | Description |
| --- | --- |
| `observations.csv.gz` | Tidy: one row per measurement, with unit and source |
| `panel.csv.gz` | Wide: entity x year x indicator |
| `indicators.csv` | Indicator registry: units, dimensions, aggregation rules, identities |
| `entities.csv` | Country and aggregate registry |
| `datapackage.json` | Machine-readable manifest |

## Scale

4,846,911 observations · 1009 indicators · 219 entities · 1750–2025

## Why the metadata matters

Each indicator carries a `unit_dimension` and an `aggregation_rule`. These are not decoration:

- **Dimension** makes unit errors detectable. Adding a currency amount to a percentage is dimensionally incoherent, and can be rejected mechanically rather than discovered in a result.
- **Aggregation rule** says how a series combines across time. Flows sum, stocks take an endpoint or average, rates take a weighted average. Summing a stock or averaging a flow produces a plausible-looking number that is simply wrong.
- **Curation status** distinguishes indicators whose metadata was verified from those carrying only what the source supplied. Only curated indicators appear here by default.

## Caveats

- `released_at` is when a value was published, distinct from the period it measures. For point-in-time analysis, filter to released_at <= your as-of date; using every row regardless gives a model information that did not exist at the time.
- World Bank publishes one database-wide release date rather than per-observation vintages, so released_at is a conservative upper bound: the value was knowable by then, possibly earlier.
- Aggregate entities (EU, World, income groups) are excluded from country-level files by default.
- Coverage is unbalanced across countries and years. Requiring complete coverage on several indicators can reduce the panel to a small, unrepresentative subset -- check missingness before listwise deletion.
- Values are as published by the source at the recorded release; macroeconomic data is revised, so results may differ against a later vintage.

## Attribution

- Ember, Yearly Electricity Data (CC BY 4.0) ([CC BY 4.0](https://ember-energy.org/creative-commons/))
- Our World in Data, CO2 and Greenhouse Gas Emissions dataset (CC BY 4.0); compiled from the Global Carbon Project ([CC BY 4.0](https://ourworldindata.org/faqs#can-i-use-or-reproduce-your-data))
- Our World in Data, Energy dataset (CC BY 4.0); compiled from Ember and the Energy Institute Statistical Review ([CC BY 4.0](https://ourworldindata.org/faqs#can-i-use-or-reproduce-your-data))
- Penn World Table 10.01, Feenstra, Inklaar & Timmer (2015), CC BY 4.0 ([CC BY 4.0](https://www.rug.nl/ggdc/productivity/pwt/))
- World Bank World Development Indicators, CC BY 4.0 ([CC BY 4.0](https://datacatalog.worldbank.org/public-licenses))

This dataset is derived from the sources above. Please cite them, not only this repackaging.

## Regenerating

```
macrodiscovery ingest && macrodiscovery curate && macrodiscovery export
```
