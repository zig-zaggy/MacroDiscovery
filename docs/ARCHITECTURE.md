# Architecture

## 1. The shape of the system

MacroDiscovery is a pipeline with a graph at its center:

```
  Sources          Ingestion         Canonical store        Analysis          Synthesis
  ───────          ─────────         ───────────────        ────────          ─────────
  World Bank ─┐                     ┌─────────────┐      ┌───────────┐
  FRED       ─┼──> Connectors ──>   │  Temporal   │ ──>  │ Analytical│ ──> Evidence ──> Hypothesis
  OWID       ─┘    + Harmonizer     │  Knowledge  │      │  Modules  │       Ledger        Report
                                    │    Graph    │      │ (N of them)│         │
                                    └─────────────┘      └───────────┘         │
                                           ▲                                    │
                                           │                                    v
                                           └──────── Validation gauntlet <──────┘
                                                     (re-queries the graph)
```

Five stages, each with a hard boundary:

1. **Connectors** fetch raw data from external sources and cache it verbatim. They never clean, never interpolate, never unit-convert.
2. **Harmonizer** turns raw source records into canonical `Observation`s: resolves country codes, converts units, attaches provenance, and records every transformation it applied.
3. **Knowledge graph** is the canonical representation. Everything downstream reads from here and only here. It is append-mostly and versioned.
4. **Analytical modules** consume graph slices and emit `Evidence`. Symbolic regression is the first; it is deliberately not the only one.
5. **Validation and synthesis** subject candidate relationships to falsification attempts and combine evidence from multiple modules into a reviewable report.

### Why the graph is in the middle

The alternative — each analysis pulling its own data — guarantees that two modules will silently disagree about what "GDP per capita, Brazil, 2015" means. Putting a single harmonized representation in the middle means disagreements between modules are substantive, not clerical. It also makes provenance a property of the store rather than something each module must reimplement.

## 2. Domain layers

The knowledge graph carries ten domain layers from the project brief. A layer is a *tag on nodes, edges, and indicators*, not a separate database. It lets a researcher scope a query ("only monetary and production variables") and lets the system report which layers a hypothesis spans.

| # | Layer | Content |
| --- | --- | --- |
| 1 | Monetary | GDP, inflation, exchange rates, debt, money supply, PPP |
| 2 | Production | Capital, labor, TFP, savings, investment |
| 3 | Trade | Trade flows and supply-chain networks |
| 4 | Composition | Sectoral and geographic structure |
| 5 | Physical | Energy, transport, mining, agriculture, materials |
| 6 | Environment | Emissions, PM2.5, land, biodiversity, resource depletion |
| 7 | Health | HALE, mortality, morbidity |
| 8 | Innovation | R&D, patents, robotics, AI adoption |
| 9 | Institutions | Education, governance, regulation |
| 10 | Financial | Financial and capital-flow networks |

Cross-layer relationships are the interesting ones — a candidate linking the physical economy to the monetary layer is more theoretically provocative than one relating two monetary aggregates that are definitionally linked. The hypothesis engine treats layer span as a ranking signal, and definitional within-layer relationships are actively filtered (see §6).

## 3. Why network science, alongside calculus

Calculus remains essential for dynamics and optimization, but it does not explicitly represent relationships *among* economic agents. Network science complements it by modeling propagation through trade, finance, supply chains, migration, and information flows.

This is an argument for the graph being the canonical store rather than a convenience layer. A country's exposure to a shock is a property of its position in a network, and that property should be a first-class queryable feature — available to every module as a variable, not something one module computes privately. Network-derived quantities (centrality, community membership, upstreamness) are materialized as indicators and become candidate variables in symbolic regression like any other.

The long-term direction: models combining differential equations for state evolution with graph-theoretic representations of structure.

## 4. Package layout

Implemented (✓) and planned. The full shape is listed so boundaries are fixed in advance and the first implementation does not accidentally couple things that should stay separate.

```
macrodiscovery/
├── docs/                         # Design: specs and decision records
├── dataset/                    ✓ # Published data products (licence-gated)
├── tests/                      ✓ # 74 tests
└── src/macrodiscovery/
    ├── types.py                ✓ # Observation, Provenance, Indicator, Entity
    ├── sources/                  # One module per external source
    │   ├── base.py             ✓ #   DataSource ABC: cache, retry, pagination
    │   ├── cache.py            ✓ #   Content-addressed raw response cache
    │   ├── licenses.py         ✓ #   Per-source redistribution gate
    │   ├── worldbank.py        ✓ #   World Bank WDI
    │   ├── comtrade.py           #   UN Comtrade (trade edges)
    │   ├── fred.py               #   FRED
    │   └── owid.py               #   Our World in Data
    ├── harmonize/                # Raw records -> canonical Observations
    │   └── worldbank.py        ✓ #   WDI harmonizer with provenance
    ├── registry/                 # The semantics that make search safe
    │   ├── entities.py         ✓ #   ISO-3166, historical entities, aggregates
    │   ├── indicators.py       ✓ #   Registry + hand-curated seed
    │   ├── curation.py         ✓ #   Assisted metadata proposals
    │   └── promote.py          ✓ #   Curation tiering (ADR-0006)
    ├── graph/                    # The temporal knowledge graph
    │   ├── store.py            ✓ #   Parquet store, panels, dataset versions
    │   ├── export.py           ✓ #   Redistributable data products
    │   ├── schema.py             #   Node/edge types
    │   └── query.py              #   Slice extraction
    ├── modules/                  # Analytical modules (the plugin surface)
    │   ├── base.py               #   AnalyticalModule ABC, Evidence types
    │   ├── symbolic/             #   Hypothesis engine (first module)
    │   ├── causal/               #   Causal discovery
    │   ├── network/              #   Network analysis
    │   ├── bayesian/             #   Bayesian modeling
    │   ├── abm/                  #   Agent-based simulation
    │   ├── timeseries/           #   Structural breaks, cointegration
    │   └── literature/           #   Literature retrieval and comparison
    ├── validation/               # The falsification gauntlet
    ├── synthesis/                # Evidence -> hypothesis reports
    └── cli.py                  ✓ # ingest / curate / export / status / panel
```

## 5. Where the philosophy is enforced

Each principle has a specific mechanism. A principle without an enforcement point is decoration.

| Principle | Enforced by |
| --- | --- |
| Interpretability | Modules must emit human-readable `Evidence`. A module that can only produce a fitted weight vector does not satisfy the contract — see `specs/module-contract.md` §3. |
| Mechanistic over curve-fitting | Dimensional-consistency checking and definitional-identity filtering in the hypothesis engine; layer-span ranking. See `specs/hypothesis-engine.md` §5. |
| Reproducibility | Every `Observation` carries provenance to the source request; every run records dataset version, code version, and seed. See `specs/data-model.md` §3. |
| Falsifiability | A `Hypothesis` is invalid without a stated refutation condition. Enforced at construction. See `specs/module-contract.md` §4. |
| Robustness | The validation gauntlet, mandatory before any candidate is reported. See `specs/validation.md`. |
| Human-in-the-loop | No automatic promotion to "finding". The system ranks and reports; a researcher decides. See §7 below. |

## 6. Guarding against spurious discovery

This deserves its own section because it is the project's central technical risk. Searching functional forms over thousands of indicators across ~200 countries and ~60 years will produce relationships with excellent fit statistics and no meaning whatsoever. Four independent guards:

**Definitional filtering.** Many macro indicators are accounting identities of each other (GDP and its expenditure components; nominal, real, and deflator). Rediscovering `Y = C + I + G + NX` is not a discovery. The indicator registry records known identities and derivation relationships, and the hypothesis engine excludes candidates that are definitionally implied. See `specs/data-model.md` §4.

**Dimensional analysis.** Candidate expressions are checked for unit coherence. An equation that adds a percentage to a dollar amount is rejected regardless of its fit. This is a cheap, strong prior that pure fit statistics cannot express.

**Multiple-comparisons accounting.** The number of expressions evaluated in a search is recorded and reported alongside every result. A p-value that ignores a search over 10^6 candidates is misleading, and the system refuses to present one without its context.

**Out-of-sample by construction.** Fit quality on the data a relationship was discovered from is treated as a screening statistic only, never as evidence. Evidence comes from held-out countries and held-out time periods. See `specs/validation.md`.

Non-stationarity compounds all of this: most macro series are trending, and two trending series correlate. Time-series-aware validation (§4 of the validation spec) is not optional.

## 7. Human-in-the-loop

The system never promotes a candidate to a "finding" on its own. Its output is a ranked, annotated report that makes a researcher's judgment faster and better-informed — showing the candidate, its validation record, the number of alternatives searched, its theoretical neighbors from the literature module, and the specific evidence that would refute it.

AI orchestration is a tool for running this pipeline and drafting synthesis, not an authority on economics. Where an AI system contributes interpretation, the output is labeled as such and kept separate from computed results.

That layer comes **last** ([ADR-0007](adr/0007-computation-before-language.md)). Every number, ranking, and validation result in the system is computed without a language model; the LLM makes output readable and questions easier to pose, and produces no finding. Removing it must leave a fully functional platform — that is the test of whether the ordering held.

## 8. Cross-cutting decisions

Recorded as ADRs in `docs/adr/`:

- [ADR-0001](adr/0001-graph-as-canonical-store.md) — Knowledge graph as the canonical representation
- [ADR-0002](adr/0002-pluggable-analytical-modules.md) — Pluggable analytical modules with a common contract
- [ADR-0003](adr/0003-symbolic-regression-backend.md) — Pluggable SR backends, PySR first
- [ADR-0004](adr/0004-provenance-everywhere.md) — Provenance attached to every observation
- [ADR-0005](adr/0005-licensing-and-openness.md) — Licensing and openness
- [ADR-0006](adr/0006-tiered-indicator-curation.md) — Tiered indicator curation for a wide data sweep
- [ADR-0007](adr/0007-computation-before-language.md) — Computation before language; LLM synthesis last
- [ADR-0008](adr/0008-publishing-data-products.md) — Publishing data products under a licence gate
