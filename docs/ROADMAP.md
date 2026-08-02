# Roadmap

Phased from a thin working slice to the full framework. Each phase produces something usable on its own — no phase exists only to enable the next one, because a project that is useless until Phase 5 will not survive to Phase 5.

Phases are ordered by dependency, not dated. Estimates would be fiction at this stage.

## Phase 0 — Foundation (current)

**Design, not code.** The specifications in `docs/specs/` and the decision records in `docs/adr/`.

The point of doing this first: the module contract determines whether causal discovery, network analysis, Bayesian modeling, and agent-based simulation can be added later without a rewrite. That is far cheaper to get right on paper than after three modules have been built against a bad interface.

**Done when:** the specs are reviewed and the open questions that block implementation are resolved. Specifically, three need answers before code: whether `Observation` carries uncertainty (`data-model.md` §7 — adding it later is a breaking change), the entity-resolution rules for historical countries, and the initial indicator registry's identity relationships.

## Phase 1 — Data spine

Connectors for World Bank WDI, FRED, and OWID. The harmonizer, entity registry, indicator registry, provenance, and content-addressed raw cache. Storage as partitioned Parquet with the graph API over it.

Deliberately unglamorous, and the highest-leverage phase in the project. Every result downstream inherits the correctness of this layer, and a provenance system retrofitted onto an existing pipeline is never complete. Getting units, entity resolution, and vintages right here is what separates a research instrument from a plausible-looking number generator.

**Usable output:** a reproducible, provenance-complete macro panel across ~200 countries and three sources — valuable to a researcher even with no analysis on top.

**Done when:** any observation can be traced to its source request and reconstructed from the raw cache; the panel round-trips through a dataset version hash.

## Phase 2 — Hypothesis engine and the gauntlet

Symbolic regression with the pluggable backend interface (PySR first, gplearn and a trivial reference backend alongside). Dimensional analysis, definitional-identity filtering, and the full validation gauntlet.

**The gauntlet ships in the same phase as discovery, not after it.** This is the single most important sequencing decision in the roadmap. A discovery module released without validation would immediately produce impressive-looking spurious relationships, and the credibility cost of publishing one would exceed anything the project gains by shipping earlier.

**Usable output:** exploratory mode (`research-orchestration.md` §1) — sweep a scoped slice of the graph, discover candidates, validate them, report survivors with full provenance and search-size context. No question required, runs unattended, useful on its own.

**Done when:** a candidate can be discovered, subjected to all seven tests, and reported with its validation record; the permutation test demonstrably rejects known-spurious relationships planted as fixtures.

## Phase 3 — The graph becomes a graph

UN Comtrade for bilateral trade edges. Network analysis as the second analytical module, with derived indicators (centrality, community, upstreamness) written back into the graph as candidate variables for symbolic regression.

Until this phase the graph is a decorated panel. This is where structural position becomes a variable and cross-country dependence becomes analyzable rather than merely acknowledged.

**Usable output:** relationships that include network position — the first results that a panel-based approach could not have produced.

**Done when:** a derived network indicator flows end to end into an SR candidate set with correct provenance and circularity filtering.

## Phase 4 — Multiple perspectives

Causal discovery and time-series/structural-break modules. Literature retrieval. Evidence synthesis across modules, including conflict presentation.

The real test of the module contract: three independent methods examining the same relationship and sometimes disagreeing. If the contract holds here, it will hold for the rest.

**Usable output:** a candidate supported by symbolic regression, a causal edge, and a network mechanism — visibly stronger than one supported by curve fitting alone — with disagreements shown rather than averaged away.

**Done when:** a multi-module run produces an evidence ledger with at least one preserved conflict, and synthesis presents it without resolving it silently.

## Phase 5 — Research orchestration

Question decomposition, premise testing, competing-hypothesis generation, four-axis ranking, and the full report. Bayesian modeling and agent-based simulation as additional modules.

The target described in `research-orchestration.md` §3 onward: a researcher asks "Why has productivity growth slowed since 2005?" and the platform tests the premise, runs every relevant module, generates rival explanations, and ranks them on predictive ability, robustness, theoretical plausibility, and novelty.

Built on Phase 2–4 machinery rather than replacing it: question-driven mode is exploratory mode plus a scope filter, a premise test, and a synthesis stage.

**The hard problem here is not orchestration.** It is preventing an LLM synthesizing evidence into fluent prose from producing confident claims the evidence does not support. Every generated claim needs a traceable link to specific evidence, and unlinked claims must be mechanically detectable. This is called out as the largest unsolved risk in `research-orchestration.md` §10, and it needs a design before Phase 5 begins, not during it.

## Cross-cutting, from Phase 1 onward

**Testing.** Property tests on harmonization invariants (units round-trip, provenance is never lost). Planted-relationship fixtures with known answers, and planted-spurious fixtures the gauntlet must reject — the latter matter more.

**Reproducibility as a test.** CI re-runs a pinned analysis against a pinned dataset version and asserts identical output. Reproducibility claimed but not tested is reproducibility that has already broken.

**Documentation.** Specs updated when the implementation diverges. A spec that lies about the code is worse than no spec.

## Explicitly deferred

- Firm-level nodes — mostly proprietary data.
- Subnational entities — schema accommodates it; resolution rules unspecified.
- Real-time/nowcasting — the framework targets structural relationships, not forecasting.
- Web interface — CLI and notebooks first; the researcher-facing surface should follow real usage rather than precede it.
- Graph database migration — the trigger is multi-hop traversal becoming a measured bottleneck, not an anticipated one ([ADR-0001](adr/0001-graph-as-canonical-store.md)).
