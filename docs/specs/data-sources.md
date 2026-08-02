# Spec: Data sources and connectors

**Status:** design · **Depends on:** `data-model.md` · **Consumed by:** `harmonize`, `graph`

First three sources: **World Bank WDI**, **FRED**, and **Our World in Data**. Together they cover most of the ten domain layers with free, redistributable, well-documented data.

## 1. The connector contract

```python
class DataSource(Protocol):
    id: SourceId
    def catalog(self) -> Iterable[SeriesDescriptor]:
        """Available series with native metadata."""
    def fetch(self, series: str, entities, periods) -> RawResponse:
        """Verbatim source response. No cleaning, no conversion."""
```

**Connectors do not clean data.** They fetch and cache verbatim. All transformation happens in the harmonizer, where it is recorded in provenance. A connector that quietly fixes a unit or drops a null makes that change invisible and unreproducible; keeping the raw response means any harmonization decision can be revisited without re-fetching, and a reviewer can check a number against exactly what the source returned.

Every response is cached to content-addressed storage, and `Provenance.raw_cache_ref` points at it. The cache is the reproducibility substrate: it makes runs offline-repeatable and survives the source changing or withdrawing a series.

Shared connector behavior — retry with backoff, rate limiting, pagination, cache-first fetching — lives in the base class. Each connector implements only its API's specifics.

## 2. World Bank WDI

**The primary source, and the default starting point.** No API key, generous rate limits, ~1,400 indicators covering nearly every domain layer, ~200 countries, back to 1960 for core series.

Notes that materially affect the harmonizer:

- Responses mix countries with aggregates (EU, OECD, income groups, "World") in one payload. Aggregates must be tagged and excluded from country-level analysis by default. This is the single easiest way to contaminate a cross-country panel, and it happens silently.
- Coverage is deeply unbalanced — a 2015 indicator with 190 countries may have 40 in 1970. Any "complete panel" here is a small, rich, unrepresentative subset.
- WDI aggregates data from national statistical offices with differing methodologies. Harmonized ≠ comparable, and cross-source testing exists partly for this reason.
- Currency series come in current US$, constant US$, current LCU, and PPP variants. These are distinct canonical indicators, never interchangeable, and mixing them is a classic silent error.

## 3. FRED

**Depth where WDI has breadth.** High-frequency US and international monetary series, ~800k series, free API key required.

Its distinguishing feature is **ALFRED vintages** — the ability to retrieve data *as it was published on a given date*. This is the only one of the three sources with true vintage support, and it makes real out-of-sample testing possible: a relationship "validated" on 2010 data that has since been revised has not been validated at all. Where a hypothesis concerns US monetary variables, vintage-aware validation should be preferred, and `Provenance.source_release` carries the vintage.

Mostly US-centric, and heavily monetary/financial. Frequency mixing (daily, monthly, quarterly) makes the `aggregation_rule` machinery load-bearing from day one.

API key handling: environment variable, never committed, and the absence of a key degrades gracefully — FRED-dependent operations report as unavailable rather than crashing the run.

## 4. Our World in Data

**Best coverage of the physical, environment, and health layers** — energy, emissions, air quality, mortality, HALE — where WDI is thinner.

OWID publishes as CSV via GitHub rather than a REST API, which makes it easy to fetch and version-pin by commit. It is itself a *compiler* of other sources (Global Carbon Project, Ember, IHME), so provenance must record OWID's upstream source, not just OWID. Without that, an "independent" cross-source check might unknowingly compare a source with itself — which would silently defeat the alternative-source validation test.

Its value for cross-source validation is high precisely because its upstream methodologies often differ from the World Bank's for the same concepts.

## 5. Harmonization

The point where three sources become one coherent dataset. Every step here is recorded as a `Transformation` in provenance.

**Entity resolution.** Sources use different country codes (WDI: ISO-3, FRED: embedded in series names, OWID: names plus ISO-3). All resolve to the canonical entity registry, including historical entities and aggregate tagging.

**Unit normalization.** To canonical units with explicit currency, scale, and basis. Currency conversion is a recorded transformation with its rate source, never an implicit step.

**Frequency alignment.** Governed by the indicator's `aggregation_rule` — flows sum, stocks take endpoint or average, rates take weighted averages. Never automatic, never guessed.

**Conflict retention.** When two sources give different values for the same canonical indicator, entity, and period, **both are kept** as separate observations with distinct provenance. Silent precedence would destroy the disagreement signal that alternative-source validation depends on. Selection between them is a query-time choice, and it is recorded.

## 6. Later sources

Ordered by expected value against the ten layers, not committed:

- **UN Comtrade** — bilateral trade flows. The most important addition, since it populates the trade edges that make the graph a graph rather than a decorated panel.
- **IMF** (IFS, BOP, GFS) — fiscal and external accounts; cross-source check on WDI.
- **Penn World Table** — TFP and capital stock, the production layer's core.
- **BIS** — cross-border banking claims; financial network edges.
- **OECD** — R&D, patents, robotics; the innovation layer.
- **EORA / WIOD / OECD ICIO** — input-output tables for supply-chain edges and upstreamness.
- **IHME GBD** — detailed health layer beyond OWID's summaries.

## 7. Open questions

- **Licensing for redistribution.** Each source's terms differ on caching and redistributing derived data. Needs review before publishing any dataset artifacts; see [ADR-0005](../adr/0005-licensing-and-openness.md).
- **Cache size.** Verbatim caching of large sources (Comtrade especially) will be substantial. Eviction policy versus permanent archival is undecided, and it interacts directly with reproducibility guarantees.
- **Vintage handling for non-vintage sources.** WDI and OWID expose no true vintages; `retrieved_at` plus the raw cache is the best available approximation, and it is weaker than ALFRED's.
