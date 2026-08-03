# ADR-0005: Licensing and openness

**Status:** accepted (code licence ratified 2026-08-03); data policy superseded by [ADR-0008](0008-publishing-data-products.md) · **Date:** 2026-08-02

> **Update (2026-08-03):** MIT is ratified; `LICENSE` is in the repository root, copyright Stuart Greenlee. The "no redistribution" default below is superseded by ADR-0008, which publishes data products behind a per-source licence gate; the per-source review requirement is retained and now mechanically enforced.

## Context

MacroDiscovery is described as "an open research framework" intended as "reusable scientific infrastructure for economists, quantitative researchers, and data scientists." Two licensing questions follow: the code license, and what may be redistributed from upstream data sources.

## Decision

**Code: MIT** (ratified 2026-08-03). Permissive licensing maximizes adoption as research infrastructure, allows use inside proprietary research settings, and imposes no friction on academic users.

**Data: no redistribution until reviewed per source.** The raw cache stays local. Any published dataset artifact requires a source-by-source terms review first.

## Rationale

For infrastructure meant to be adopted, permissive beats copyleft: a bank's research desk or a central bank using this internally is a success, and GPL would exclude that use for no gain to the project. The reciprocity copyleft buys matters most for end-user applications, which this is not.

The data question is separate and more constrained, because the terms are not ours to choose. World Bank data is largely CC BY 4.0 with attribution required. FRED aggregates series whose terms vary by originating provider — some are not redistributable, and FRED's terms are not uniform across its 800k series. OWID is CC BY, but it compiles upstream sources with their own terms, so OWID's license does not by itself settle what may be redistributed.

The safe default is therefore: cache locally, distribute code and the *recipes* for fetching data, not the data itself. This costs reproducibility convenience — a reviewer must re-fetch rather than download a pinned dataset — which is a real loss, and the mitigation is that the request fingerprint and transformation record make re-fetching deterministic.

## Consequences

Permissive code licensing means a fork could be commercialized without contributing back. Accepted; adoption matters more here than reciprocity.

No redistributable dataset means reproduction requires network access and API keys, and results can drift if a source revises data between fetches. This is why `source_release` and vintage handling matter, and it strengthens the case for preferring vintage-aware sources where available.

**Open items:** ~~ratify MIT~~ (done); review each source's terms before publishing any dataset artifact (now enforced by the licence gate, ADR-0008); determine whether a derived-indicator dataset (network centralities, which are computed rather than copied) is distributable where the underlying data is not.

## Alternatives rejected

**GPL/AGPL** — ensures contributions flow back, excludes much of the intended institutional audience.

**Redistribute cached data for convenience** — much better reproducibility, and likely violates several sources' terms. Not acceptable without a per-source review.
