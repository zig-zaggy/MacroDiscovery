# ADR-0004: Provenance attached to every observation

**Status:** accepted · **Date:** 2026-08-02

## Context

"Reproducibility and complete data provenance" is a stated project principle. The implementation question is granularity: provenance per dataset, per series, or per observation.

## Decision

Every `Observation` carries a `Provenance` record: source, native series id, retrieval time, source release/vintage where available, request fingerprint, the ordered list of transformations applied, and a pointer to the verbatim cached raw response.

Connectors never clean data. All transformation happens in the harmonizer, where it is recorded.

## Rationale

The test of a provenance system is whether any number in a published result can be reconstructed from scratch by a skeptical reviewer. Dataset-level provenance fails that test as soon as one dataset is assembled from three sources with different unit conventions and vintages — which is the normal case here, not an edge case.

Observation-level granularity is what makes cross-source conflict retention possible. When World Bank and OWID report different CO₂ values for the same country-year, both are kept as distinct observations distinguished by provenance. That disagreement is a signal the validation gauntlet uses directly (alternative-source testing), and coarser provenance would force a silent choice between them.

The connector/harmonizer split exists because a connector that quietly fixes a unit makes that fix invisible and unreproducible. Keeping the raw response means harmonization decisions can be revisited without re-fetching, and a reviewer can check a number against exactly what the source returned.

Retrofitting this later is not realistic. Provenance added after the fact is provenance with gaps, and the gaps are exactly where the interesting errors hide.

## Consequences

Any number traces to its source request; runs are offline-repeatable from cache; harmonization is revisable; vintage effects are analyzable. The costs are real: storage overhead per observation, a raw cache that will be large (Comtrade especially), and a discipline that every contributor must maintain.

Provenance completeness is enforced by property tests, not convention. Convention decays.

## Alternatives rejected

**Dataset-level provenance** — cheap, insufficient for multi-source data, and unable to represent cross-source conflict.

**Provenance as optional metadata** — lower overhead, and it would be absent exactly where it is most needed.

**Cleaning in connectors** — simpler pipeline, makes transformations invisible and irreproducible.
