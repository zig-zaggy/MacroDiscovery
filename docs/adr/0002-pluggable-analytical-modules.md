# ADR-0002: Pluggable analytical modules with a common evidence contract

**Status:** accepted · **Date:** 2026-08-02

## Context

Symbolic regression is the first analytical module, and the brief names seven more: causal discovery, network analysis, Bayesian modeling, agent-based simulation, time-series analysis, literature retrieval, and automated robustness testing. Each produces a different kind of output, and none is authoritative.

The design question is whether to build symbolic regression well now and generalize later, or define the interface first.

## Decision

Define `AnalyticalModule` and a common `Evidence` type before implementing any module. Symbolic regression implements this interface with no privileged status. Modules register by name and are orchestrated over a shared `GraphSlice`.

Three requirements are enforced by the contract:

1. **`explain()` is mandatory** — a module must render its evidence in prose a domain expert can evaluate.
2. **`support` is module-internal**, deliberately not a p-value or any cross-module-comparable scalar.
3. **`caveats` are emitted by the module itself** — it states the threats to its own evidence.

## Rationale

Generalizing from one implementation reliably produces an interface shaped by that implementation's accidents. The contract was instead checked against all eight planned modules (`module-contract.md` §5), and two of them changed its design: agent-based simulation forced `DataRequirement` to express calibration targets rather than variable lists, and network analysis forced an explicit write-back path for derived indicators. Neither would have surfaced from generalizing symbolic regression.

`explain()` is mandatory because interpretability is a stated project principle, and a principle without an enforcement point is decoration. It rules out a module that emits only a fitted weight vector — not because prediction is unwelcome, but because unexplainable output cannot enter synthesis.

`support` is module-internal because an R² and a conditional-independence test statistic are not on one scale. Forcing a common metric would manufacture false precision. Synthesis instead combines evidence by *agreement across independent methods*, which is both more honest and more informative.

## Consequences

New modules are additive, third-party modules are possible via entry points, and evidence from different methods can be compared on agreement. Synthesis cannot compute a single confidence number — accepted deliberately, since such a number would be false precision.

The interface will need revision as real modules land. It is specified, not frozen; the goal is that revisions are amendments rather than rewrites.

## Alternatives rejected

**Build SR first, generalize later** — cheaper now, and the resulting interface would encode SR's assumptions (fixed panel in, statistic out), which ABM and literature retrieval both violate.

**Common numeric confidence across modules** — convenient for ranking, statistically meaningless.

**Modules write directly to a shared database** — flexible, and it would destroy provenance and reproducibility.
