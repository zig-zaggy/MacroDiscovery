# Spec: Master data schema

**Status:** design · **Supersedes parts of:** `data-model.md`, `knowledge-graph.md` · **Consumed by:** every connector, module, and store

The canonical shape of everything the framework stores. Written after six sources and 6.2 million observations were in hand, because the gaps only became visible with real data in the store.

## 1. What the current schema cannot express

Three limits, each blocking one of the project's stated goals.

**Relations have nowhere to go.** `Observation` is `(entity, indicator, period) → value`: one entity per fact. "Germany exported $47bn to France in 2015" involves *two* entities and cannot be stored. This is why the knowledge graph has no edges — not an oversight in the graph code, but a schema limit. Trade, capital flows, migration, supply chains, and ownership are all blocked behind it.

**Concepts are not distinguished from measurements.** `NY.GDP.MKTP.CD`, `PWT.RGDPE`, and `FRED.GDP` all measure gross domestic product with different methodologies, vintages, and units. Nothing in the schema says so. Cross-source validation — a test the gauntlet already lists — cannot run without it, and a search treats three measures of one thing as three independent variables, which inflates apparent significance.

**Curation is a binary tier over an unverified proposal.** `CURATED` means "someone or something filled in the metadata", not "the metadata was checked against the data". The EDA pass found 22 indicators whose stored units contradicted their own values, all auto-promoted. The tier needs to record *how* an entry earned its status.

## 2. The five stored types

```
Entity          who or what          countries, sectors, instruments, firms
Concept         what is measured     "gross domestic product", "CO2 emissions"
Indicator       a specific measure   NY.GDP.MKTP.CD -- one operationalisation
Observation     a unary fact         (entity, indicator, period) -> value
Relation        a binary fact        (source, target, kind, period) -> value
```

`Observation` and `Relation` are the two fact types. Everything else is the metadata that makes a fact interpretable, and all five carry `Provenance` and `released_at`.

### 2.1 `Relation`

```python
@dataclass(frozen=True)
class Relation:
    source: EntityId          # Directed: source -> target
    target: EntityId
    kind: RelationKind        # TRADES_WITH, LENDS_TO, MIGRATES_TO, ...
    period: Period
    value: float
    unit: Unit
    provenance: Provenance
    commodity: CommodityId | None = None   # Optional third dimension
    flags: frozenset[Flag] = frozenset()
    released_at: date | None = None
    reported_by: EntityId | None = None    # See below
```

**`reported_by` is not optional decoration.** Bilateral trade is famously asymmetric: A's reported exports to B rarely match B's reported imports from A, sometimes by tens of percent. Both directions are stored with the reporting side recorded, and reconciliation is an explicit, flagged transformation. Averaging them silently would destroy a signal that is itself informative — the discrepancy tracks smuggling, transfer pricing, and statistical capacity.

**Why a separate type rather than generalising `Observation`.** A unary fact and a binary fact have genuinely different shapes: relations need direction, a reporting side, and an optional commodity dimension, while observations need none of those. Folding both into one type makes every unary query pay for machinery it does not use, and would touch every existing panel extraction, module, and test. Two simple types beat one type with a mode flag.

### 2.2 `Concept`

```python
@dataclass(frozen=True)
class Concept:
    id: ConceptId             # "gdp.nominal", "co2.emissions.territorial"
    label: str
    layer: Layer
    dimension: str            # The dimension any measure of this must have
    definition: str           # What it means, in words
    broader: ConceptId | None = None   # A shallow hierarchy
```

An `Indicator` gains `concept: ConceptId | None`. That single link is what enables three things the framework already claims to do:

- **Cross-source validation.** The gauntlet's alternative-source test needs to know which indicators are comparable. Today it cannot run.
- **Redundancy control in search.** Three measures of GDP are not three independent variables. Without concepts, a search treats them as such and overstates what it found.
- **Honest coverage reporting.** "How much of the monetary layer do we cover?" is a question about concepts, not indicator counts.

Concepts are deliberately coarse. This is not an ontology project: a few hundred concepts covering what the framework actually analyses, not a complete taxonomy of economics.

### 2.3 Curation provenance

`CurationTier` becomes three states, and gains a record of how the entry got there:

| Tier | Meaning |
| --- | --- |
| `UNCURATED` | Source metadata only. Withheld from automated search. |
| `PROPOSED` | Metadata inferred but not checked against data. Withheld. |
| `VALIDATED` | Metadata checked against the value distribution and consistent. Eligible for search. |

```python
@dataclass(frozen=True)
class CurationRecord:
    tier: CurationTier
    method: str               # "hand", "proposed:name-parenthetical", "validated:distribution"
    checks_passed: tuple[str, ...]
    checks_failed: tuple[str, ...]
    reviewed_by: str | None = None
    note: str = ""
```

The distinction between `PROPOSED` and `VALIDATED` is the lesson of the 22 mis-scaled indicators. All of them were auto-promoted from a plausible label and would have entered automated search with units wrong by a factor of 100, silently disabling dimensional analysis exactly where it was trusted. A tier that cannot tell "inferred" from "checked" cannot prevent that.

## 3. Validation as a promotion gate

Curation is checked against the data before it counts, using the same principle the EDA pass established: **detect by contradiction between the claimed metadata and the observed values, never by guessing a correction.** A silent rescale would fabricate a number wearing a plausible unit.

Checks a proposal must survive:

| Check | What it catches |
| --- | --- |
| Range plausibility | A share of a population with a median of 3,200 is not a share |
| Sign | A count, mass, area or energy that goes negative |
| Dimension agreement | Indicators of one concept whose dimensions disagree |
| Cross-source magnitude | Two measures of one concept differing by orders of magnitude |
| Variation | A series constant across every entity carries no information |

A proposal failing any check stays `PROPOSED` with the failure recorded, and is not silently corrected. The failure record is what makes hand curation efficient: a curator sees which specific check failed rather than facing an undifferentiated backlog of 28,000.

## 4. Storage

Parquet, partitioned by type. Relations partition by `kind` and period; bilateral data is large — trade at HS 6-digit is orders of magnitude beyond the current store.

```
data/store/
  observations/  indicator=<id>/data.parquet
  relations/     kind=<kind>/year=<year>/data.parquet
  registry/      entities.json  concepts.json  indicators.json
```

Writes stay atomic (temp file plus `os.replace`), and `dataset_version` hashes both stores.

## 5. Migration

Additive, so nothing breaks. `Relation` is new; `Concept` is new; `Indicator.concept` defaults to `None`; existing `CURATED` entries map to `VALIDATED` where they are hand-seeded and `PROPOSED` where they were auto-promoted — which is honest about what was actually checked, and immediately shrinks the searchable set until validation runs.

That shrinkage is the point. The searchable set has been overstated since auto-promotion landed.

## 6. Open questions

- **Concept granularity.** Is "GDP" one concept or several (nominal, real, PPP)? Leaning several, since their dimensions differ and dimension is a concept-level property.
- **Relation aggregation.** Summing bilateral trade to a country total must not double-count re-exports. Needs a rule before Comtrade lands.
- **Firms as entities.** The schema accommodates them; the data is mostly proprietary.
- **Time-varying relation attributes.** A trade edge has value, volume, and commodity mix that all vary within a year. Currently one row per (pair, kind, period, commodity).
