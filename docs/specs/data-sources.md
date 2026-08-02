# Spec: Data sources and connectors

**Status:** design · **Depends on:** `data-model.md` · **Consumed by:** `harmonize`, `graph`

Phase 1 acquires **a wide sweep of macroeconomic data across all ten domain layers, from free and open sources.** This spec defines the connector contract, the source set, and how breadth is made safe.

Breadth is the point. A discovery framework restricted to the variables someone already thought to include can only rediscover what that person expected. But breadth without curation is how a search over thousands of unit-less variables produces dimensional nonsense at scale — which is why §5 exists.

## 1. The connector contract

```python
class DataSource(Protocol):
    id: SourceId
    layers: frozenset[Layer]          # Which domain layers this source serves
    def catalog(self) -> Iterable[SeriesDescriptor]:
        """Available series with native metadata."""
    def fetch(self, series: str, entities, periods) -> RawResponse:
        """Verbatim source response. No cleaning, no conversion."""
```

**Connectors do not clean data.** They fetch and cache verbatim. All transformation happens in the harmonizer, where it is recorded in provenance. A connector that quietly fixes a unit makes that change invisible and unreproducible; keeping the raw response means any harmonization decision can be revisited without re-fetching, and a reviewer can check a number against exactly what the source returned.

Every response is cached to content-addressed storage, with `Provenance.raw_cache_ref` pointing at it. The cache is the reproducibility substrate: it makes runs offline-repeatable and survives a source changing or withdrawing a series.

Shared behavior — retry with backoff, rate limiting, pagination, cache-first fetching, resumable bulk downloads — lives in the base class. Each connector implements only its API's specifics. With this many sources, that base class earns its keep quickly.

`catalog()` matters more than it looks: it enumerates what a source offers so ingestion can sweep broadly rather than requiring every series to be named in advance.

## 2. Priority tiers

Sources are built in three tiers. The tiering is about *sequencing within Phase 1*, not about excluding anything.

**Tier A — the spine.** WDI, Comtrade, IMF, Penn World Table, OWID, FRED. Together these cover the majority of all ten layers and provide the trade edges that make the graph a graph.

**Tier B — layer depth.** BIS, OECD, IHME, Ember, FAO, IEA, UNIDO, WIPO, V-Dem, ILO. Each fills a layer that Tier A covers only thinly.

**Tier C — opportunistic.** Ad-hoc datasets filling demonstrated gaps: EPI, Barro-Lee education, UN Population Division, GEM, Comin-Hobijn technology diffusion.

## 3. Sources by layer

| Layer | Primary sources | Notes |
| --- | --- | --- |
| 1. Monetary | WDI, IMF (IFS), FRED, BIS | FRED for high-frequency and vintages; BIS for credit aggregates |
| 2. Production | Penn World Table, WDI, OECD, ILO | PWT is the core: TFP, capital stock, labor share |
| 3. Trade | **UN Comtrade**, WTO, OECD ICIO | Bilateral flows by commodity — the graph's main edge set |
| 4. Composition | UNIDO, WDI, OECD (STAN), ILO | Sectoral value added and employment |
| 5. Physical | IEA, Ember, FAO, USGS, BP/EI | Energy, agriculture, minerals, materials |
| 6. Environment | OWID, Global Carbon Project, FAO, EPI | Emissions, PM2.5, land use, resource depletion |
| 7. Health | IHME (GBD), WHO, WDI | HALE, mortality, morbidity |
| 8. Innovation | WIPO, OECD (MSTI), IFR | R&D, patents, robotics; AI adoption is thin |
| 9. Institutions | V-Dem, Worldwide Governance Indicators, Barro-Lee | Governance, education, regulation |
| 10. Financial | BIS, IMF (CPIS, CDIS), World Bank | Cross-border claims and investment positions — financial edges |

### Sources warranting specific notes

**World Bank WDI** — the breadth backbone. No API key, ~1,400 indicators, ~200 countries, back to 1960. Three traps: responses mix countries with aggregates (EU, OECD, income groups, "World") in one payload, and aggregates must be tagged and excluded from country-level analysis by default — the easiest way to silently contaminate a panel. Coverage is deeply unbalanced across time. And currency series come in current US$, constant US$, current LCU, and PPP variants that are distinct indicators, never interchangeable.

**UN Comtrade** — bilateral trade by commodity, and the highest-value single addition because it populates the trade edges. It is also the largest and most awkward: rate-limited, paginated, enormous at HS 6-digit detail, and famously asymmetric (A's reported exports to B rarely match B's reported imports from A). Both directions are retained with the reporting side recorded; reconciliation is an explicit flagged transformation, never a silent average. Bulk download is preferred over the API where available.

**FRED** — depth where WDI has breadth, and the only source with true **ALFRED vintages**: data as it was published on a given date. This makes genuine out-of-sample testing possible, since a relationship "validated" on 2010 data that has since been revised has not been validated at all. Free API key required; heavily US-centric and monetary. Its frequency mixing makes the `aggregation_rule` machinery load-bearing from day one.

**Penn World Table** — the production layer's core. TFP, capital stock, and labor share are not well covered elsewhere, and the whole table is a single versioned download. Version pinning matters: PWT revisions change historical values materially.

**Our World in Data** — best coverage of physical, environment, and health layers. Published as version-pinnable CSV via GitHub. It is a *compiler* of other sources (Global Carbon Project, Ember, IHME), so provenance must record OWID's upstream source, not just OWID — otherwise an "independent" cross-source check might unknowingly compare a source with itself, silently defeating the alternative-source validation test.

**BIS and IMF CPIS/CDIS** — the financial layer's edges: cross-border banking claims and bilateral investment positions. Sparser and more lagged than trade data, and the only route to a financial network.

**IHME GBD** — health layer depth beyond WDI's summaries. Large downloads, restrictive-ish terms; review before redistributing anything derived.

**V-Dem** — the institutions layer, with a caveat worth stating: many of its indicators are expert-coded judgments with uncertainty intervals, not measurements. They should be flagged as such, and they are the strongest argument for adding an uncertainty field to `Observation` (`data-model.md` §7).

## 4. Harmonization

Where many sources become one coherent knowledge base. Every step is recorded as a `Transformation` in provenance.

**Entity resolution.** Sources use different country codes (WDI: ISO-3, FRED: embedded in series names, Comtrade: UN M49 numeric, OWID: names plus ISO-3). All resolve to the canonical entity registry, including historical entities and aggregate tagging.

**Unit normalization.** To canonical units with explicit currency, scale, and basis. Currency conversion is a recorded transformation with its rate source, never implicit.

**Frequency alignment.** Governed by the indicator's `aggregation_rule` — flows sum, stocks take endpoint or average, rates take weighted averages. Never automatic, never guessed.

**Conflict retention.** When two sources give different values for the same canonical indicator, entity, and period, **both are kept** as separate observations with distinct provenance. Silent precedence would destroy the disagreement signal that alternative-source validation depends on. Selection between them is a recorded query-time choice.

## 5. Making breadth safe: tiered curation

Ingesting thousands of indicators without semantic metadata would let dimensional analysis and identity filtering silently fail — the very filters that keep automated search honest. Full hand-curation of everything would take longer than the rest of the project.

The resolution ([ADR-0006](../adr/0006-tiered-indicator-curation.md)):

**Curated tier** — a few hundred core indicators with complete metadata: dimension, unit, aggregation rule, stationarity prior, accounting identities, and cross-source mappings. Eligible for automated search.

**Uncurated tier** — everything else, ingested with source metadata only and marked `UNCURATED`. Fully queryable, visible to researchers, usable in targeted analysis where a human has confirmed the semantics. **Excluded from automated symbolic-regression search** until promoted, because a variable with no dimension cannot be dimensionally checked and a variable with no identity record cannot be checked for circularity.

Promotion is incremental and demand-driven, prioritized by what analysis actually reaches for. The registry is a versioned data file, not code — an economist can curate an indicator without writing Python, which is what makes the promotion pipeline sustainable.

## 6. Open questions

- **Licensing for redistribution.** Terms differ per source on caching and redistributing derived data. Needs review before publishing any dataset artifact; see [ADR-0005](../adr/0005-licensing-and-openness.md).
- **Cache size.** Verbatim caching across this many sources — Comtrade at commodity detail especially — will be large. Eviction versus permanent archival interacts directly with reproducibility guarantees, and needs a decision before bulk ingestion starts.
- **Comtrade commodity granularity.** HS 6-digit is enormous; 2-digit may lose the supply-chain structure that makes trade edges interesting. Needs testing against real queries.
- **Vintage handling for non-vintage sources.** Only FRED exposes true vintages. `retrieved_at` plus the raw cache is a weaker approximation for everything else.
