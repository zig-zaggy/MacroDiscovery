# ADR-0003: Pluggable symbolic regression backends, PySR first

**Status:** accepted · **Date:** 2026-08-02

## Context

The hypothesis engine needs a symbolic regression implementation. PySR is the strongest available but depends on Julia, which is meaningful installation friction for a Python package. gplearn is pure Python and weaker. The field is active enough that today's best choice will not stay best.

## Decision

Define a `SymbolicRegressionBackend` protocol. **PySR is the first and default backend**, shipped as an optional extra (`pip install macrodiscovery[pysr]`); the core package installs without Julia. gplearn and a trivial exhaustive-search reference backend are planned alongside it.

Backends return a **backend-independent parsed expression tree**, never a native object.

## Rationale

PySR first because its multi-objective search over the accuracy/complexity Pareto front matches what this project wants — not the best-fitting expression but the simplest one that fits well enough — and because it supports dimensional constraints natively, which lets unit coherence be pushed into the search rather than applied as a post-filter.

Optional rather than required because a hard Julia dependency in the core package would block installation for users who want the data spine, the graph, or another module. The core is useful without SR.

The common expression tree is the load-bearing part of this decision. Dimensional checking, identity filtering, serialization, ranking, and validation all operate on expressions, and if any of them touched a PySR object, "pluggable" would be a fiction. The trivial reference backend exists mainly to prove they do not: it makes the module's tests fast and dependency-free, and a test suite that passes on it is evidence the abstraction is real.

## Consequences

Backends can be swapped or added without touching downstream code, and CI runs without Julia. The cost is a translation layer per backend and an abstraction that may not fit a future backend with a fundamentally different output shape.

Backend identity and version are recorded in provenance, since results are not guaranteed identical across backends.

## Alternatives rejected

**PySR only, as a hard dependency** — simpler, blocks installation for non-SR users, and couples the project to one implementation's lifetime.

**gplearn only** — no friction, meaningfully weaker search; the quality gap matters for a project whose output is the expressions themselves.

**Write our own SR** — full control, and a large distraction from the framework, which is the actual contribution.
