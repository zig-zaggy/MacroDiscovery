# ADR-0008: Publishing data products under a licence gate

**Status:** accepted · **Date:** 2026-08-02 · **Revises:** [ADR-0005](0005-licensing-and-openness.md)

## Context

ADR-0005 concluded "no redistribution until reviewed per source" and kept all data local. That was the right default before any source had been reviewed, but it left the project's most immediately useful artefact — a harmonized, unit-explicit, provenance-complete macro dataset — unavailable to anyone.

The project owner asked for data products to be committed to the repository under free licences. The question is not *whether* to publish but how to publish without breaching terms, given that "free to use" and "free to redistribute" are different permissions and several macro sources grant only the first.

## Decision

Publish derived data products to `dataset/`, gated by a per-source licence check.

`macrodiscovery.sources.licenses` records a reviewed `Redistribution` status per source. `export_dataset` calls `check_publishable()` before writing anything, and the gate **raises** on any non-permitted source rather than filtering it out.

Sources reviewed so far: **World Bank** (CC BY 4.0) and **Penn World Table** (CC BY 4.0) are `PERMITTED`. **UN Comtrade** and **IHME** are `RESTRICTED`. **OWID** and **FRED** are `UNREVIEWED` — both compile upstream sources with heterogeneous terms, so neither carries a blanket permission of its own.

Unknown sources default to `UNREVIEWED`, so the gate fails closed.

Exports are curated-only by default: indicators whose units and aggregation rules are unverified are excluded.

## Rationale

The gate raises rather than filters because a silent drop is the more dangerous failure. An export that quietly excluded a restricted source would produce an incomplete dataset that *looks* complete — no warning in the file, nothing for a consumer to notice — whereas a refusal is immediately visible and forces an explicit decision. Refusing to run is recoverable; publishing a subset believed to be the whole is not.

Failing closed on unknown sources matters because connectors will be added faster than licences are reviewed. If the default were permissive, adding a connector would silently add a publishing permission that nobody granted. Requiring an explicit entry means the review happens.

Curated-only by default follows the same reasoning as ADR-0006: an indicator with an unverified dimension carries metadata we do not stand behind, and a consumer reading the CSV cannot distinguish verified from guessed. Publishing it would export our uncertainty as though it were fact.

Committing the products rather than only the code is a real gain for reproducibility. A reader can inspect the data without API keys, network access, or a multi-hour ingestion, and the `dataset_version` hash in the manifest ties published numbers to the run that produced them.

## Consequences

The repository carries data that must be regenerated when sources revise. The manifest records `dataset_version`, generation time, and source releases, so staleness is detectable rather than silent.

Repository size grows with coverage. Currently ~1.5 MB compressed for 64,787 observations; Comtrade at commodity detail would be orders of magnitude larger and is restricted anyway. If size becomes a problem the answer is a release artefact or Git LFS, not a silent narrowing of what is published.

ADR-0005's "no redistribution" default is superseded, but its per-source review requirement is retained and now mechanically enforced rather than merely stated.

Attribution obligations are real: CC BY requires crediting the source. The exported `README.md` and `datapackage.json` carry attribution for every contributing source.

## Alternatives rejected

**Keep everything local (ADR-0005 as written)** — safest, and it withholds the project's most useful current artefact for no benefit once a source has actually been reviewed.

**Publish everything, attribute generously** — simplest, and it breaches terms for IHME and Comtrade regardless of attribution. Attribution is not a substitute for a redistribution grant.

**Filter restricted sources silently during export** — convenient, and it produces an incomplete dataset indistinguishable from a complete one. Rejected as the worst option on the list.

**Publish uncurated indicators too** — broader coverage, and it ships unverified units as though they were checked, which is precisely the failure ADR-0006 exists to prevent.
