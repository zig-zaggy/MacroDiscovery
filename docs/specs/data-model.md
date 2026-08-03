# Spec: Data model

**Status:** design · **Depends on:** nothing · **Consumed by:** `knowledge-graph.md`, `data-sources.md`, every module

The canonical representation of a measured value, the metadata that makes it interpretable, and the provenance that makes it reproducible.

## 1. `Observation`

The atomic record. One measurement of one indicator for one entity at one time.

```python
@dataclass(frozen=True)
class Observation:
    entity: EntityId          # ISO-3166 alpha-3, or a graph node id
    indicator: IndicatorId    # Registry key — see §4
    period: Period            # Year, quarter, or month; see §2
    value: float
    unit: UnitId              # Explicit. Never inferred at use time.
    provenance: Provenance    # See §3
    flags: frozenset[Flag]    # ESTIMATED, PROVISIONAL, IMPUTED, BREAK_IN_SERIES
    uncertainty: Uncertainty | None   # Interval where the source provides one
```

Design commitments, each of which prevents a specific class of silent error:

**Units are explicit and always present.** The most common way a macro pipeline produces nonsense is by adding a value in millions to one in billions, or mixing current and constant currency. `unit` is required at construction and carries currency, scale, and basis (current/constant with base year). Dimensional analysis in the hypothesis engine reads this field.

**Missing means absent.** There is no `Observation` with a null value. A gap in the data is the absence of a record. This forces every module to handle missingness deliberately rather than inheriting a silent `NaN` from a dataframe. Macro panels are extremely unbalanced — a variable available for 190 countries in 2015 may exist for 40 in 1975 — and pretending otherwise distorts every result.

**`flags` preserve source qualifications.** Statistical agencies mark estimates, provisional figures, and breaks in series. Discarding those marks loses information that matters: a structural break flagged by the source is exactly what the time-series module should know about, and a hypothesis resting on imputed values deserves a caveat.

**Frozen.** Observations are never mutated. A correction is a new observation with a new provenance record, and the old one is retained. This is what makes a dataset version reproducible after the fact.

**Uncertainty is optional but present in the type.** Most sources publish point estimates and leave it `None`. Some do not: IHME's health estimates carry confidence intervals, and V-Dem's institutional indicators are expert-coded judgments with credible intervals — for those, the interval *is* the measurement, and discarding it would misrepresent an estimate as an observation. The field is on the core type from the start because adding it later would mean rewriting every stored observation and every module signature.

```python
@dataclass(frozen=True)
class Uncertainty:
    lower: float
    upper: float
    kind: UncertaintyKind    # CONFIDENCE_95 / CREDIBLE_95 / EXPERT_RANGE / ...
```

Modules may ignore it, and most initially will. But a hypothesis resting on indicators whose intervals span the effect being claimed deserves a caveat, and that check is impossible if the data was discarded at ingestion.

## 2. `Period`

Macro data arrives annual, quarterly, and monthly. `Period` carries frequency explicitly and supports well-defined comparison and aggregation.

Aggregation across frequencies is *never* automatic. Converting quarterly to annual requires knowing whether the indicator is a flow (sum), a stock (endpoint or average), or a rate (weighted average) — and getting it wrong is invisible in the output. The indicator registry (§4) records `aggregation_rule`, and conversion is an explicit, provenance-recorded transformation.

## 3. `Provenance`

Every observation traces back to a specific external request. This is the reproducibility principle made concrete.

```python
@dataclass(frozen=True)
class Provenance:
    source: SourceId              # "worldbank", "fred", "owid"
    source_series: str            # Native identifier, e.g. "NY.GDP.MKTP.CD"
    retrieved_at: datetime
    source_release: str | None    # Vintage/release ID where the source gives one
    request_fingerprint: str      # Hash of the exact request made
    transformations: tuple[Transformation, ...]  # Ordered, applied by harmonizer
    raw_cache_ref: str            # Pointer to the verbatim cached response
```

`transformations` is an ordered record of everything the harmonizer did — unit conversion, currency rebasing, entity remapping, frequency aggregation — each with its parameters. Given the raw cache and this list, any observation is reconstructible from scratch. That is the actual test of provenance, and the design target is that a reviewer can verify a number end to end without trusting the pipeline.

**Revisions matter.** Macro data is revised, sometimes substantially. A result computed against 2019-vintage GDP may not reproduce against 2024-vintage data. `source_release` and `retrieved_at` make vintage explicit; where a source exposes true vintages (FRED ALFRED does), the connector records it, and analysis can pin a vintage rather than silently drifting.

### 3.1 `released_at` and point-in-time queries

`Observation.released_at` records **when a value was published**, distinct from `period` (what it measures) and `Provenance.retrieved_at` (when we fetched it). Three different dates that are easy to conflate and expensive to confuse.

This is what makes a predictive model honest. A Q1 GDP estimate published in April must not reach a model forecasting in March — and the failure mode if it does is silent. Nothing errors; the backtest simply scores well on information that did not exist, and the model fails in live use for reasons the backtest cannot reveal.

```python
panel = store.as_of_panel(indicators, as_of=date(2015, 3, 1))
```

returns only observations published on or before that date. Two properties matter:

**It fails closed.** An observation with no known `released_at` is treated as *not* knowable and excluded. Assuming availability is exactly the optimistic error that produces flattering backtests, so the default must be the pessimistic one.

**It reports what it excluded.** `Panel.dropped["excluded_unreleased_at_as_of"]` carries the count, so a thin point-in-time panel is visibly thin rather than quietly so.

Source support varies. WDI publishes one database-wide release date — a coarse upper bound, conservative and therefore safe. FRED/ALFRED exposes true per-observation vintages and will support genuine vintage reconstruction. Market data (`market-data.md` §4) is the easy case: prices are never revised, so `released_at` is the session date.

This field was added to the core type before any predictive work began, because retrofitting it would mean re-fetching every observation and rewriting every module signature. See `world-model.md` §5.

## 4. Indicator registry

The registry is what makes the framework more than a spreadsheet aggregator. It holds the semantics that automated search needs in order to avoid nonsense.

```python
@dataclass(frozen=True)
class Indicator:
    id: IndicatorId               # Canonical, source-independent
    label: str
    layer: Layer                  # One of the ten domain layers
    curation: CurationTier        # CURATED / UNCURATED — see §4.1
    unit: UnitId | None           # Required when CURATED
    dimension: Dimension | None   # For dimensional analysis: [currency], [energy]/[time], ...
    aggregation_rule: AggRule | None  # FLOW / STOCK_END / STOCK_AVG / RATE_WEIGHTED
    stationarity_prior: Stationarity | None
    identities: tuple[Identity, ...]  # Definitional relationships — see below
    derived_from: tuple[IndicatorId, ...] | None
    source_mappings: Mapping[SourceId, str]  # Canonical id -> native series ids
```

Two fields do the anti-spurious-discovery work described in `ARCHITECTURE.md` §6:

**`dimension`** enables dimensional analysis. A candidate expression that adds a currency amount to a percentage is dimensionally incoherent and is rejected before its fit is ever considered. This encodes physical and accounting sense as a hard prior, which no amount of fit statistics can supply.

**`identities`** records definitional relationships: GDP equals the sum of its expenditure components; real times deflator equals nominal; a per-capita measure is a ratio of two others. The hypothesis engine excludes candidates that are definitionally implied. Rediscovering an accounting identity with R²=0.999 looks like a triumph and is worth nothing, and without this field it is the single most likely first "discovery" the system would produce.

`source_mappings` is the many-to-one bridge from native series identifiers to canonical indicators, and it is where conflicts get resolved: when World Bank and OWID both provide CO₂ emissions with differing methodology, both are retained as distinct observations of the same canonical indicator with differing provenance. Cross-source disagreement is a signal, not an error, and the validation gauntlet uses it directly (alternative-data-source testing).

The registry is a versioned data file, not code — reviewable by an economist without reading Python. Adding an indicator must not require a code change, and that property is what makes the curation pipeline below sustainable.

### 4.1 Curation tiers

Phase 1 acquires a wide sweep across all ten layers — thousands of indicators. Hand-curating every one before any analysis could run would take longer than the rest of the project; ingesting them all without semantics would let the dimensional and identity filters fail silently, which is worse. The resolution is two tiers ([ADR-0006](../adr/0006-tiered-indicator-curation.md)):

**`CURATED`** — full metadata: dimension, unit, aggregation rule, stationarity prior, identities, and cross-source mappings. A few hundred core indicators covering the concepts economic theory actually reaches for. **Eligible for automated search.**

**`UNCURATED`** — ingested with source metadata only. Fully stored, queryable, and visible to researchers; usable in targeted analysis where a human has confirmed what the variable means. **Excluded from automated symbolic-regression search.**

The exclusion is not conservatism, it is a correctness requirement. A variable with no `dimension` cannot be dimensionally checked; a variable with no `identities` record cannot be checked for definitional circularity. Admitting uncurated indicators to automated search would disable exactly the filters that keep the search honest, and it would do so invisibly — the search would still run and still produce confident-looking output.

Promotion is incremental and demand-driven: when analysis reaches for an uncurated indicator, curating it is the unblocking step. Coverage statistics per layer are reported so the curated tier's gaps are visible rather than assumed.

## 5. Entity resolution

Countries are not stable. The USSR became fifteen states; Germany reunified; Sudan split; Yugoslavia dissolved in stages. A panel that silently treats "Germany" as one continuous series across 1990 is lying about its data.

The entity registry holds ISO-3166 alpha-3 codes plus historical entities with validity intervals and successor/predecessor relationships. Aggregates (EU, OECD, "World", income groups) are marked as such and excluded from country-level analysis by default — a frequent and easily missed contamination, since World Bank data returns aggregates alongside countries in the same response.

Where a discontinuity exists, the default is to break the series and flag it rather than to splice. Splicing is available as an explicit, provenance-recorded transformation.

## 6. Panels

Modules consume panels: entity × period × indicator, extracted from the graph. The panel type carries its own missingness map and the dataset version hash rather than hiding either.

Balancing strategy is a parameter of extraction, never a default. Listwise deletion across many indicators can silently reduce a 190-country panel to a handful of rich ones, and any result from that panel is about rich countries, not about economies. The extraction records how many entities and periods each strategy dropped, and that record travels into `Evidence.caveats`.

This is not a hypothetical. Measured against the real ingested WDI data (1990–2023), requiring complete coverage on four ordinary monetary indicators — GDP, inflation, real interest rate, government debt — reduces **214 countries to 1** (Iceland). Government debt alone is 77% missing. A pipeline that silently listwise-deletes and then reports a cross-country finding is reporting a finding about Iceland.

## 7. Open questions

- **Subnational entities.** The schema assumes country-level. Regional data (US states, EU NUTS regions) would enrich analysis considerably. The `EntityId` type is designed to accommodate a hierarchy; the resolution rules are unspecified.
- **Firm-level nodes.** The brief mentions firms "where available". Ownership and supply-chain data is mostly proprietary; deferred until a licensable source is identified.
- **Uncertainty propagation.** ~~Whether `Observation` carries uncertainty~~ — **resolved 2026-08-02:** it does, as an optional field (§1). What remains open is how uncertainty propagates through analysis: whether symbolic regression should weight observations by interval width, and whether a hypothesis whose effect size is smaller than its inputs' intervals should be automatically caveated. Deferred to Phase 2, when there is a module to propagate it through.
- **Curation coverage targets.** How much of each layer must reach `CURATED` before automated search over that layer is meaningful. A layer with three curated indicators will produce thin results and may mislead about what the data can support.
