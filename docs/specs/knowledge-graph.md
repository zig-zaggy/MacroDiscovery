# Spec: Temporal knowledge graph

**Status:** design · **Depends on:** `data-model.md` · **Consumed by:** `module-contract.md`, every module

Instead of treating countries as independent rows in a spreadsheet, represent the economy as a temporal knowledge graph. This is the canonical representation consumed by all analytical tools.

## 1. Why a graph rather than a panel

A panel encodes the assumption that observations are independent across rows. For macroeconomics that assumption is false in an interesting way: Germany's outcomes depend on its trade partners, its currency union, and its position in supply chains. Those dependencies *are the subject matter*, and a table cannot express them.

The practical payoff is that structural position becomes a queryable feature. "Countries two hops upstream of semiconductor production" is a graph query; in a panel it is a bespoke join a researcher writes, gets subtly wrong, and cannot reuse. Network-derived quantities computed once (centrality, community, upstreamness) become variables available to every module, including symbolic regression.

The graph does not replace panels. Modules mostly consume panels — extracted *from* the graph (§5), which keeps the dependency structure available and the definitions consistent.

## 2. Nodes

| Type | Examples | Notes |
| --- | --- | --- |
| `Country` | DEU, BRA, historical entities | Validity intervals; see `data-model.md` §5 |
| `Sector` | ISIC/NACE classes | Hierarchical; classification revisions are versioned |
| `Commodity` | Crude oil, wheat, lithium, semiconductors | HS/SITC codes where applicable |
| `Currency` | EUR, USD | Regime changes as attributes over time |
| `Port` | Rotterdam, Shanghai | Physical chokepoints |
| `Infrastructure` | Pipelines, cables, grid interconnects | Sparse; added where data exists |
| `Firm` | — | Deferred; mostly proprietary data |
| `Institution` | ECB, IMF, WTO | Membership edges carry regime information |

Nodes carry layer tags, validity intervals, and attributes that may themselves be time-varying.

## 3. Edges

Edges are the relationships that make the graph worth building.

| Type | Direction | Weight | Layer |
| --- | --- | --- | --- |
| `TRADES_WITH` | Directed | Value, volume, by commodity | Trade |
| `SUPPLIES` | Directed | Input share | Trade |
| `INVESTS_IN` | Directed | FDI/portfolio stock or flow | Financial |
| `LENDS_TO` | Directed | Claims outstanding | Financial |
| `MIGRATION_TO` | Directed | Persons | Composition |
| `TRANSMITS_ENERGY` | Directed | Capacity, flow | Physical |
| `SHARES_CURRENCY` | Undirected | — | Monetary |
| `MEMBER_OF` | Directed | — | Institutions |
| `CITES` / `LICENSES` | Directed | Count | Innovation |

**Every edge is time-scoped.** An edge exists over an interval with attributes that vary within it. Trade between two countries in 1995 is a different fact from trade in 2020, and the graph must not collapse them. This is what makes the graph *temporal* rather than a snapshot, and it is the main source of storage and query complexity — accepted deliberately, because a static graph would make the propagation questions the project exists to ask unanswerable.

Edges carry the same `Provenance` as observations. Bilateral trade data is notoriously asymmetric — A's reported exports to B rarely match B's reported imports from A — so the reporting side is recorded, both directions are retained, and reconciliation is an explicit, flagged transformation rather than a silent averaging.

## 4. Storage

Requirements: temporal edges, versioned snapshots, reproducible extraction, tolerable performance on a laptop for the first phases.

**Decision: start with a columnar tabular store** (Parquet, one file per node/edge/observation type, partitioned by period), with a thin graph API over it. Not a graph database.

The reasoning: the dominant access pattern in early phases is bulk panel extraction, which columnar storage serves far better than a graph database. Multi-hop traversal is initially rare and handled adequately by loading the relevant edge slice into an in-memory graph (NetworkX or igraph). This keeps the dependency footprint small, the storage format portable and inspectable, and versioning trivial — a dataset version is a content hash over a set of files.

The graph API is defined independently of storage so that migrating to a real graph database (Neo4j, Kùzu) later is a backend swap, not a rewrite. The trigger for that migration: when multi-hop traversal becomes a bottleneck in practice — not before. See [ADR-0001](../adr/0001-graph-as-canonical-store.md).

## 5. `GraphSlice`

The unit of data handed to a module. Immutable, self-describing, and reproducible from its own manifest.

```python
@dataclass(frozen=True)
class GraphSlice:
    panel: Panel                        # entity × period × indicator
    subgraph: Subgraph                  # Nodes and time-scoped edges in scope
    indicators: Mapping[IndicatorId, Indicator]   # Units, dimensions, identities
    entities: Mapping[EntityId, Entity]
    dataset_version: str                # Content hash — pins the extraction
    extraction: ExtractionRecord        # Filters, balancing, what was dropped
```

`dataset_version` is what makes a result reproducible: re-running against the same hash guarantees the same input. `extraction` records what the query discarded — how many entities the balancing strategy dropped, which aggregates were excluded — and that record propagates into `Evidence.caveats`, so a result derived from 12 surviving countries says so in the report.

The slice carries indicator metadata rather than requiring a registry lookup, so that dimensional analysis and identity filtering work on the slice alone. A module needs no ambient state.

## 6. Derived indicators

Network analysis writes back into the graph: centrality, community membership, upstreamness, trade-weighted exposure. These become ordinary indicators available to every module.

Derived indicators are marked as derived, record the producing module and version in provenance, and are recomputed rather than stored across dataset versions where cheap. The one rule that matters: **a derived indicator must never be treated as independent evidence of the structure it was computed from.** Finding that trade centrality predicts an outcome is interesting; finding that trade centrality predicts trade volume is circular. The registry records the inputs to each derived indicator, and the hypothesis engine's identity filter uses that record to exclude circular candidates.

## 7. Open questions

- **Edge temporal granularity.** Annual for trade is settled; financial flows are available quarterly. Mixed edge frequencies within one graph need a resolution rule.
- **Sector classification changes.** ISIC revisions break comparability across time. Concordance tables exist but are lossy; whether to store both classifications or map to one canonical revision is undecided.
- **Graph size.** ~200 countries × ~60 years × several edge types with commodity detail is large enough that naive full loads will not fit comfortably in memory. Partitioning strategy needs testing against real trade data before Phase 2.
