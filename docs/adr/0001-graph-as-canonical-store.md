# ADR-0001: Knowledge graph as the canonical store

**Status:** accepted · **Date:** 2026-08-02

## Context

Modules need macro data. The obvious approach is for each to load the panel it needs. The brief calls instead for a temporal knowledge graph as "the canonical representation consumed by multiple analytical tools."

## Decision

A single harmonized temporal knowledge graph is the canonical store. Every module reads from it and only from it, receiving an immutable `GraphSlice` rather than querying directly.

Storage is **partitioned Parquet with a graph API over it**, not a graph database. In-memory traversal (NetworkX/igraph) handles multi-hop queries on loaded edge slices.

## Rationale

Without a canonical store, two modules will silently disagree about what "GDP per capita, Brazil, 2015" means — different vintages, different unit conventions, different aggregate handling. Those disagreements are invisible and they contaminate synthesis, which depends on modules examining *the same* data.

A graph rather than a panel because dependence between countries is the subject matter, not a nuisance. Structural position becomes a queryable feature available to every module instead of a bespoke join each researcher writes and gets subtly wrong.

Parquet rather than a graph database because the dominant early access pattern is bulk panel extraction, which columnar storage serves far better. It also keeps dependencies light, storage inspectable, and dataset versioning trivial — a version is a content hash over a file set.

## Consequences

Cross-module comparison is meaningful, provenance lives in one place, and network-derived indicators are shared rather than recomputed. The cost is an ingestion layer that must be built before any analysis runs, and a temporal edge model that is genuinely more complex than a table.

Multi-hop traversal will eventually be slow. **Migration trigger:** when traversal is a measured bottleneck in real use — not before. The graph API is defined independently of storage so migration is a backend swap.

## Alternatives rejected

**Per-module data loading** — fastest to start, guarantees silent inconsistency, makes synthesis unsound.

**Graph database from day one** (Neo4j, Kùzu) — better traversal, worse bulk extraction, heavier dependency, and premature until traversal load is known.

**Relational store** — adequate for panels, awkward for temporal edges, and no better than Parquet at the queries that matter early.
