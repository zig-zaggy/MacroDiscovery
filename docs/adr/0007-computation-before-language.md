# ADR-0007: Computation before language — LLM synthesis last

**Status:** accepted · **Date:** 2026-08-02

## Context

The brief notes that "modern AI systems can orchestrate complex research workflows," and the v5.0 target involves natural-language questions and readable research reports. An LLM layer is clearly part of the eventual system.

The question is when it lands. Early synthesis would make output readable much sooner and would demo well. It is also where the project's credibility is most easily destroyed.

## Decision

The LLM layer is **Phase 6, last, and optional**. Everything through Phase 5 — data, graph, all analytical modules, validation, competing-hypothesis generation, and four-axis ranking — is computed with no language model involved.

Hypothesis generation in Phase 5 is template- and evidence-driven: rival explanations assembled from evidence patterns and literature retrieval. Terse and structured rather than eloquent, and complete.

**Test of the ordering:** removing Phase 6 must leave a fully functional platform.

## Rationale

An LLM synthesizing evidence produces fluent, confident text whether or not the evidence supports it. In a framework whose entire purpose is separating real relationships from plausible-looking noise, a component that generates plausible-looking text is the sharpest available foot-gun. A single published report containing a confidently-stated finding the data did not support would cost more credibility than the readability gains of shipping it early.

Building computation first makes the fabrication problem tractable rather than merely deferred. By Phase 6 every claim a synthesis layer might make already exists as a computed, validated, provenance-backed record — so generated prose can be *checked against* that record, and claims lacking a traceable link to specific evidence become mechanically detectable. Build synthesis first and there is nothing to check against; the LLM's output would be the primary artifact rather than a rendering of one.

There is also a sequencing argument independent of risk. Prose over incomplete analysis papers over the gaps: a report that reads well can mask a validation gauntlet that is not yet wired up. Keeping output terse and structured until Phase 5 keeps the gaps visible, which is what makes them get fixed.

The user's framing — a cherry on top — is the right one. The cherry goes on a finished cake.

## Consequences

Output is unpolished for most of the project's life: structured records and tables rather than readable narrative. Demos are less impressive, and natural-language questions are unavailable until Phase 6 — Phase 5 questions are posed as structured `ResearchQuestion` objects.

In exchange, the system is verifiable at every stage, and the guard against fabrication is designed against a complete computed record rather than invented alongside the thing it guards.

When Phase 6 does land, three constraints hold: every generated claim links to specific evidence; unlinked claims are mechanically detectable; and generated text is visually distinct from computed results in every report. These are requirements on the phase, not aspirations.

## Alternatives rejected

**LLM synthesis early, for usability** — much better demos and reports, and it risks the project's central asset. A computational discovery framework that publishes an unsupported finding has failed at the one thing it exists to do.

**LLM in the middle of the pipeline** — as a module proposing hypotheses for testing. Genuinely interesting, and it needs the full validation machinery in place first to be safe. Revisitable after Phase 6.

**No LLM at all** — maximally safe, and it forgoes real value in question decomposition and reporting. The brief explicitly anticipates AI orchestration.
