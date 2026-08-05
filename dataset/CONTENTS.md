# What this dataset contains

The data files themselves are **not committed** — they are large, and the redistribution decision is still open ([ADR-0008](../docs/adr/0008-publishing-data-products.md)). This page documents what running the code produces, so you can decide whether it is worth the fetch before you make it.

Everything below is built from **free, publicly available sources**. No credentials are needed except for FRED, which is optional.

## Scale

**6.2 million observations · 1,063 indicators · 219 countries · 1750–2026**

Roughly 6.06 million (98%) carry a `released_at` date recording when the value was *published*, distinct from the period it measures. That is what makes point-in-time queries possible — see [Why release dates matter](#why-release-dates-matter).

## By source

| Source | Observations | Indicators | Entities | Years | Licence |
| --- | ---: | ---: | ---: | --- | --- |
| [World Bank WDI](https://data.worldbank.org/) | 4,338,592 | 967 | 219 | 1960–2025 | CC BY 4.0 |
| [FRED / ALFRED](https://fred.stlouisfed.org/) | 1,303,911 | 44 | 1 (US) | 1901–2026 | mixed — see below |
| [OWID CO₂](https://github.com/owid/co2-data) | 263,255 | 12 | 204 | 1750–2024 | CC BY 4.0 |
| [Penn World Table 10.01](https://www.rug.nl/ggdc/productivity/pwt/) | 164,468 | 18 | 180 | 1950–2019 | CC BY 4.0 |
| [OWID Energy](https://github.com/owid/energy-data) | 88,368 | 13 | 205 | 1965–2025 | CC BY 4.0 |
| [Ember](https://ember-energy.org/) | 45,228 | 9 | 202 | 2000–2025 | CC BY 4.0 |

**FRED is excluded from any published dataset.** It aggregates ~800k series whose terms vary by originating provider, and some forbid redistribution. It is fetchable and analysable locally; the licence gate refuses to export it. Everything else is CC BY 4.0 and redistributable with attribution to the original source.

## Relations: the graph's edges

Alongside country-year observations, the relation store holds **directed, dated facts about country pairs** — this is what makes the knowledge graph a graph:

| Kind | Rows | Source | What it is |
| --- | ---: | --- | --- |
| `trades_with` | 399,442 | [UN Comtrade](https://comtrade.un.org/) | Bilateral goods flows 2015–2022, both reporting sides kept (`reported_by` records which side said so); ~18,000 pairs per year have both accounts, and the gaps between them are data (HKG→CHN differs 44× — entrepôt accounting) |
| `migrates_to` | 197,402 | [UN DESA IMS 2024](https://www.un.org/development/desa/pd/content/international-migrant-stock) | Migrant stocks by origin and destination, 1990–2024 (5-year steps), CC BY 3.0 IGO |
| `remits_to` | 10,227 | [World Bank KNOMAD](https://www.knomad.org/) | Bilateral remittance estimates 2021, USD millions, CC BY 4.0 |
| `distance` | 46,600+ | [CEPII Gravity](https://www.cepii.fr/CEPII/en/bdd_modele/bdd_modele_item.asp?id=8) | Great-circle km per pair (Etalab 2.0) |
| `adjacent_to`, `shares_language`, `colonial_tie` | 8,000+ | CEPII Gravity | Contiguity, common official language, colonial ties |
| `member_of` | 8,000+ | curated + CEPII | EU, euro area, OPEC, OECD accession histories (hand-curated, verified); WTO membership per country-year (from Gravity) |

Comtrade rows are cacheable and analysable locally but excluded from any published dataset (restricted licence); the rest of the edge kinds are redistributable with attribution.

Derived from these edges, back into the observation store: 10 network-position indicators (`NET.TRADE.*`: strength, degree, eigenvector and betweenness centrality, concentration, community) and two spatial lags (`NET.TRADE.PARTNER_GROWTH`, `NET.TRADE.PARTNER_GDPPC` — export-weighted partner GDP growth and income level, the spillover channel as an ordinary variable).

## By domain layer

All ten layers from the architecture have real coverage:

| Layer | Curated indicators | Observations |
| --- | ---: | ---: |
| Monetary | 97 | 658,949 |
| Production | 206 | 818,082 |
| Trade | 139 | 779,629 |
| Composition | 110 | 990,503 |
| Physical | 62 | 304,580 |
| Environment | 40 | 435,621 |
| Health | 94 | 388,490 |
| Innovation | 31 | 69,223 |
| Institutions | 138 | 300,394 |
| Financial | 136 | 1,405,351 |

## By frequency

| Frequency | Observations |
| --- | ---: |
| Annual | 4,900,671 |
| Weekly | 911,544 |
| Monthly | 188,217 |
| Daily | 182,202 |
| Quarterly | 21,188 |

Daily and weekly series come from FRED — Treasury yields, VIX, the S&P 500, oil, credit spreads. Mixing them with annual macro data requires an explicit alignment rule; the framework never forward-fills silently.

## What the files look like

| File | Description |
| --- | --- |
| `observations.csv.gz` | Tidy: one row per measurement, with unit, flags, `released_at`, and source |
| `panel.csv.gz` | Wide: entity × year × indicator |
| `indicators.csv` | Registry: units, dimensions, aggregation rules, accounting identities |
| `entities.csv` | Countries and aggregates, with region and income group |
| `datapackage.json` | Machine-readable manifest with provenance and attribution |

Compressed, the redistributable subset is roughly **80 MB**.

## Why the metadata matters

Each indicator carries a `unit_dimension` and an `aggregation_rule`. These are not decoration:

- **Dimension** makes unit errors mechanically detectable. Adding a currency amount to a percentage is dimensionally incoherent and can be rejected before its fit is ever considered.
- **Aggregation rule** says how a series combines across time. Flows sum, stocks take an endpoint or average, rates take a weighted average. Summing a stock or averaging a flow produces a plausible-looking number that is simply wrong.
- **Curation status** separates indicators whose metadata was verified from those carrying only what the source supplied. Only curated indicators are exported, and only they enter automated search.

Of ~29,500 World Bank indicators in the catalogue, 1,281 are curated. The rest are queryable but withheld from automated search, because an indicator without a dimension cannot be dimensionally checked.

## Why release dates matter

A Q1 GDP estimate published in April must not reach a model forecasting in March. FRED makes this concrete — real GDP for Q1 2024 was published five times:

| Released | Value |
| --- | ---: |
| 2024-04-25 | 22,768.9 |
| 2024-05-30 | 22,749.8 |
| 2024-06-27 | 22,758.8 |
| 2024-09-26 | 23,053.5 |
| 2025-09-25 | 23,082.1 |

A 1.4% spread — easily enough to flip a result. `store.as_of_panel(indicators, as_of=date)` returns only what had been published by that date, taking the latest revision available then. Observations with no known release date are excluded rather than assumed available, because assuming availability is the optimistic error that produces flattering backtests.

## Known limitations

**Coverage is deeply unbalanced.** Requiring complete data on four ordinary monetary indicators (GDP, inflation, real interest rate, government debt) over 1990–2023 reduces **214 countries to 1**. Check missingness before any listwise deletion; the panel extraction records what each balancing strategy dropped.

**Aggregates are excluded by default.** World Bank responses mix countries with aggregates (EU, OECD, World, income groups) in one payload. These are tagged and kept out of country-level files unless asked for.

**315 curated indicators are missing**, of which 310 are the World Bank `DT.*` external-debt block, which returns 502 on the bulk endpoint.

**Values are as published at the recorded release.** Macro data is revised; results computed against one vintage may differ against another.

## Reproducing it

```bash
pip install -e .
macrodiscovery curate                     # build the indicator registry
macrodiscovery ingest --via-csv --resume  # World Bank (~1,000 indicators, slow: throttled)
macrodiscovery ingest-bulk                # OWID, Ember, Penn World Table
macrodiscovery ingest-fred                # FRED (needs a free API key)
macrodiscovery ingest-trade --start 2015 --end 2022 --both-directions --resume  # Comtrade (hours; resumable)
macrodiscovery memberships                # curated EU/EMU/OPEC/OECD member-years
macrodiscovery ingest-gravity             # CEPII distance/contiguity/language/colony + WTO
macrodiscovery ingest-bilateral           # KNOMAD remittances + UN DESA migrant stocks
macrodiscovery network --write            # derive NET.TRADE.* position indicators
macrodiscovery spatial --write            # derive trade-weighted partner indicators
macrodiscovery validate --write           # check curation metadata against the data
macrodiscovery export                     # write this dataset
```

FRED needs a free key from [fredaccount.stlouisfed.org/apikeys](https://fredaccount.stlouisfed.org/apikeys), placed in `data/.env` as `FRED_API_KEY=...`.

Raw responses are cached verbatim, so re-running costs nothing for work already done, and `--resume` skips indicators already stored. A full first run takes several hours, dominated by World Bank throttling.

## Attribution

If you use data produced by this code, cite the **original sources**, not this repository:

- World Bank, World Development Indicators (CC BY 4.0)
- Our World in Data, Energy dataset (CC BY 4.0)
- Our World in Data, CO₂ and Greenhouse Gas Emissions dataset (CC BY 4.0)
- Ember, Yearly Electricity Data (CC BY 4.0)
- Penn World Table 10.01 — Feenstra, Inklaar & Timmer (2015) (CC BY 4.0)
- CEPII Gravity V202211 — Conte, Cotterlaz & Mayer (2022), CEPII WP 2022-05 (Etalab 2.0)
- United Nations DESA, Population Division — International Migrant Stock 2024 (CC BY 3.0 IGO)
- World Bank / KNOMAD, Bilateral Remittance Estimates (CC BY 4.0)
- Federal Reserve Bank of St. Louis, FRED (local use only)
- UN Comtrade (local use only)
