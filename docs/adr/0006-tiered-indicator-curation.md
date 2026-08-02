# ADR-0006: Tiered indicator curation

**Status:** accepted · **Date:** 2026-08-02

## Context

Phase 1 acquires a wide sweep of macroeconomic data across all ten domain layers from free sources — thousands of indicators across WDI, Comtrade, IMF, PWT, OWID, FRED, BIS, OECD, IHME, and more.

The framework's defenses against spurious discovery depend on indicator semantics. Dimensional analysis needs `dimension`. Definitional-identity filtering needs `identities`. Circularity checking needs `derived_from`. Frequency alignment needs `aggregation_rule`. None of that arrives from a source API — it is hand-curated.

Two bad options: curate everything before analysis (a very long Phase 1, delaying all validation of the design), or ingest everything raw (breadth immediately, filters silently disabled).

## Decision

Two tiers on the indicator registry.

**`CURATED`** — full metadata. A few hundred core indicators covering the concepts economic theory reaches for. Eligible for automated symbolic-regression search.

**`UNCURATED`** — ingested with source metadata only. Stored, queryable, visible to researchers, usable in targeted analysis where a human has confirmed the semantics. Excluded from automated search until promoted.

Promotion is incremental and demand-driven. Per-layer curation coverage is reported.

## Rationale

The exclusion of uncurated indicators from automated search is a correctness requirement, not conservatism. A variable with no dimension cannot be dimensionally checked; a variable with no identity record cannot be checked for circularity. Admitting uncurated indicators would disable the filters that keep automated search honest — and it would do so *invisibly*, since the search would still run and still produce confident-looking expressions. A silently weakened filter is worse than an absent one, because nobody compensates for it.

The tiering also matches how the data will actually be used. The long tail of WDI contains many near-duplicate, thinly-covered, or definitionally derivative series. Curating them ahead of demand would be substantial work with low expected return, and demand-driven promotion puts the effort where analysis actually goes.

Keeping uncurated indicators fully visible and queryable matters: a researcher who knows what a variable means can use it deliberately today. The restriction is specifically on *automated* search, where no human is checking each variable's semantics — which is exactly the setting where missing metadata does damage.

## Consequences

Broad coverage lands in Phase 1 without waiting on exhaustive curation, and analysis can begin against a safe core. Curation becomes ongoing work across every phase rather than a blocking prerequisite.

The costs are real. Automated search sees only part of the data, so a genuine relationship involving an uncurated indicator will be missed until someone promotes it — the discovery framework has a blind spot, and it is a deliberate one. Per-layer coverage reporting exists so the blind spot is visible rather than assumed away, since a layer with three curated indicators will produce thin results that could be mistaken for evidence of absence.

Curation quality becomes a correctness dependency. A wrong `dimension` or a missing identity is worse than an absent one, because it produces confident filtering that is wrong. Curated entries need review, and the registry being a versioned data file rather than code is what makes that review accessible to an economist.

## Alternatives rejected

**Curate everything first** — safest filters, and it delays every other phase behind work that has no feedback loop to tell you when it is good enough.

**Ingest wide, curate lazily, allow all in search** — fastest to broad results, and it disables the anti-spurious filters exactly when breadth makes them most necessary. The first "discovery" would likely be an accounting identity or a dimensional absurdity.

**Infer metadata automatically from source descriptions** — attractive, and unreliable in the way that matters. Inferred dimensions that are subtly wrong would be worse than absent, and there is no cheap way to know which ones are wrong. Viable later as a *suggestion* step for human curation, not as a substitute.
