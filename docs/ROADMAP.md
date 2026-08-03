# Roadmap

Phased from a broad data foundation to the full framework. Each phase produces something usable on its own — no phase exists only to enable the next one, because a project that is useless until Phase 5 will not survive to Phase 5.

Phases are ordered by dependency, not dated. Estimates would be fiction at this stage.

The sequencing principle: **build the complete computational system first, add language last.** Everything through Phase 5 is measured, validated, and reportable without any LLM involvement. Synthesis is a cherry on top of a system that already works.

## Phase 0 — Foundation (current)

**Design, not code.** The specifications in `docs/specs/` and the decision records in `docs/adr/`.

The point of doing this first: the module contract determines whether causal discovery, network analysis, Bayesian modeling, and agent-based simulation can be added later without a rewrite. That is far cheaper to get right on paper than after three modules have been built against a bad interface.

**Done when:** the specs are reviewed and the open questions that block implementation are resolved. Three need answers before code: whether `Observation` carries uncertainty (`data-model.md` §7 — adding it later is a breaking change), the entity-resolution rules for historical countries, and the license ratification in [ADR-0005](adr/0005-licensing-and-openness.md).

## Phase 1 — All the data

**A wide sweep of macroeconomic data across all ten domain layers, from free and open sources.** This is the largest phase in the project and the one everything else rests on.

Connectors for the full source set in `docs/specs/data-sources.md` §3 — WDI, FRED, OWID, UN Comtrade, IMF, Penn World Table, BIS, OECD, IHME, Ember, FAO, UNIDO, WIPO, V-Dem, and others as gaps appear. Bilateral trade and financial flows are included here, not deferred, so the knowledge graph has real edges from the start rather than being a decorated panel.

Alongside the connectors: the harmonizer, entity registry, provenance, content-addressed raw cache, and partitioned Parquet storage with the graph API over it.

**Tiered indicator curation** ([ADR-0006](adr/0006-tiered-indicator-curation.md)) is what makes this breadth safe. A few hundred core indicators get full hand-curated metadata — dimensions, aggregation rules, accounting identities — and are eligible for automated search. Everything else is ingested with source metadata only, marked `UNCURATED`, and excluded from symbolic regression until promoted. Wide coverage immediately, without unit-less variables producing dimensional nonsense.

Deliberately unglamorous, and the highest-leverage phase in the project. Every result downstream inherits the correctness of this layer, and a provenance system retrofitted onto an existing pipeline is never complete.

**Usable output:** a reproducible, provenance-complete macroeconomic knowledge base — ~200 countries, all ten layers, country-year panels plus bilateral trade and financial edges — valuable to a researcher with no analysis on top. This is the single artifact most likely to be useful to other people even if the rest of the project stalls.

**Done when:** all ten layers have real coverage; any observation traces to its source request and reconstructs from the raw cache; the graph round-trips through a dataset version hash; the core indicator tier is curated and identity-complete.

## Phase 2 — Hypothesis engine and the gauntlet

Symbolic regression with the pluggable backend interface (PySR first, gplearn and a trivial reference backend alongside). Dimensional analysis, definitional-identity filtering, and the full validation gauntlet.

**The gauntlet ships in the same phase as discovery, not after it.** This is the most important sequencing decision in the roadmap. A discovery module released without validation would immediately produce impressive-looking spurious relationships, and the credibility cost of publishing one would exceed anything the project gains by shipping earlier. The risk scales with Phase 1's breadth: more indicators means more spurious relationships available to find.

**Usable output:** exploratory mode (`research-orchestration.md` §1) — sweep a scoped slice of the graph, discover candidates, validate them, report survivors with full provenance and search-size context. No question required, runs unattended.

**Done when:** a candidate can be discovered, subjected to all seven tests, and reported with its validation record; the permutation test demonstrably rejects known-spurious relationships planted as fixtures.

## Phase 3 — Network analysis

Network analysis as the second analytical module, over the trade and financial edges built in Phase 1. Derived indicators — centrality, community membership, upstreamness, trade-weighted exposure — written back into the graph as candidate variables for symbolic regression.

This is where structural position becomes a variable and cross-country dependence becomes analyzable rather than merely acknowledged.

**Usable output:** relationships that include network position — the first results a panel-based approach could not have produced.

**Done when:** a derived network indicator flows end to end into an SR candidate set with correct provenance and circularity filtering.

## Phase 4 — Multiple perspectives

Causal discovery, time-series/structural-break, and Bayesian modules. Literature retrieval. Evidence synthesis across modules, including conflict presentation. Agent-based simulation where mechanisms warrant it.

The real test of the module contract: several independent methods examining the same relationship and sometimes disagreeing. If the contract holds here, it will hold for the rest.

**Usable output:** a candidate supported by symbolic regression, a causal edge, and a network mechanism — visibly stronger than one supported by curve fitting alone — with disagreements shown rather than averaged away.

**Done when:** a multi-module run produces an evidence ledger with at least one preserved conflict, and synthesis presents it without resolving it silently.

## Phase 5 — Orchestration and ranking

Question decomposition, premise testing, competing-hypothesis generation, four-axis ranking, and the full report — all computed, with no language model involved.

A researcher asks "Why has productivity growth slowed since 2005?"; the platform tests the premise, runs every relevant module, assembles rival explanations from evidence patterns, and ranks them on predictive ability, robustness, theoretical plausibility, and novelty.

Hypothesis generation at this stage is **template- and evidence-driven**: rival explanations assembled from evidence patterns and from literature retrieval, not written by an LLM. The output is structured and terse rather than eloquent, and it is complete — every ranking axis computed, every claim traceable to evidence.

**Done when:** a question runs end to end and produces a ranked competing-hypothesis set with a premise test, preserved conflicts, and stated gaps.

## Phase 6 — Market data and predictive modelling

Daily OHLCVT (`market-data.md`): instruments, indexes, and commodities as entities; daily bars as observations; frequency alignment against the macro layers. Free sources first — Stooq, plus FRED's daily financial series.

This is where `as_of_panel` earns its keep. Every predictive model is built against what was knowable at the time, never against current data, and the machinery for that was built in Phase 1 precisely so it could not be skipped here.

The realistic first world-model prototype (`world-model.md` §6): US monetary policy, Treasury financing, rates, equities, volatility, and macro indicators — nearly all of it from FRED. One connector, one licensing review, real daily-to-quarterly frequency mixing, and a system dense enough that propagation is visible.

**Usable output:** honest backtests. A forecasting model evaluated on point-in-time data, with lookahead bias excluded by construction rather than by discipline.

## Phase 7 — Language synthesis (the cherry on top)

An LLM layer over a system that already works: natural-language question decomposition, prose rendering of evidence, narrative synthesis of competing hypotheses, and readable research reports.

**Deliberately last, and deliberately optional.** By this point every number, ranking, and validation result exists without it. The LLM makes output readable and questions easier to pose; it does not produce any finding. Removing this layer must leave a fully functional platform — that is the test of whether the phase ordering held.

**The hard problem is preventing plausible fabrication.** An LLM synthesizing evidence produces fluent, confident text whether or not the evidence supports it. Every generated claim needs a traceable link to specific evidence, unlinked claims must be mechanically detectable, and generated text must be visually distinct from computed results in every report. Deferring this phase buys the ability to check generated prose against a complete computed record — which is exactly the guard that makes it tractable, and it would not exist if synthesis came earlier.

## Cross-cutting, from Phase 1 onward

**Testing.** Property tests on harmonization invariants (units round-trip, provenance is never lost). Planted-relationship fixtures with known answers, and planted-spurious fixtures the gauntlet must reject — the latter matter more.

**Reproducibility as a test.** CI re-runs a pinned analysis against a pinned dataset version and asserts identical output. Reproducibility claimed but not tested is reproducibility that has already broken.

**Curation as ongoing work.** Promoting indicators from `UNCURATED` to curated continues across every phase, prioritized by what analysis actually reaches for.

**Documentation.** Specs updated when the implementation diverges. A spec that lies about the code is worse than no spec.

## Beyond: the world model

`world-model.md` describes the long-horizon target — a continuously updated representation of the global economy, learning `S_{t+1} = F(S_t, A_t, Z_t)`. It is the destination, not a phase, and the gap between here and there is data acquisition and linking measured in years rather than modelling ideas.

Two of its requirements were built early because they are cheap now and ruinous to retrofit: `released_at` on every observation, and daily/weekly frequencies. Three are deliberately deferred until there is something to attach them to: the event store, the document and language layer, and the estimated latent-state layer.

## Explicitly deferred

- Firm-level nodes — mostly proprietary data.
- Subnational entities — schema accommodates it; resolution rules unspecified.
- Licensed/paid sources (WIOD, EORA, Refinitiv) — free sources first; revisit when a gap is demonstrated.
- Real-time/nowcasting — the framework targets structural relationships, not forecasting.
- Web interface — CLI and notebooks first; the researcher-facing surface should follow real usage.
- Graph database migration — the trigger is multi-hop traversal becoming a measured bottleneck, not an anticipated one ([ADR-0001](adr/0001-graph-as-canonical-store.md)).
