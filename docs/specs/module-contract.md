# Spec: The analytical module contract

**Status:** design · **Depends on:** `knowledge-graph.md`, `data-model.md` · **Consumed by:** every analysis, `validation.md`, `synthesis`

This is the central abstraction of the framework. Symbolic regression is the first analytical module — not the only one. Getting this interface right matters more than getting any single module right, because it determines whether causal discovery, network analysis, Bayesian modeling, agent-based simulation, time-series analysis, and literature retrieval can be added later without redesigning the system.

The organizing idea: **each module produces evidence that is synthesized, rather than treated as definitive.** No module is authoritative. Synthesis operates over a common evidence type, so a claim supported by symbolic regression, a causal graph, and a network mechanism is visibly stronger than one supported by curve fitting alone.

## 1. The interface

```python
class AnalyticalModule(ABC):
    """A source of evidence about macroeconomic relationships."""

    name: str                       # "symbolic_regression", "causal_discovery", ...
    version: str                    # Module version, recorded in every run
    evidence_kinds: frozenset[str]  # What this module can emit

    @abstractmethod
    def requirements(self, question: ResearchQuestion) -> DataRequirement:
        """Declare the graph slice this module needs.

        Called before execution so the orchestrator can fetch once and share
        across modules, and so a module can decline a question it cannot serve.
        """

    @abstractmethod
    def run(self, data: GraphSlice, context: RunContext) -> ModuleResult:
        """Execute the analysis. Must be deterministic given the same slice,
        context, and seed."""

    @abstractmethod
    def explain(self, evidence: Evidence) -> str:
        """Render a piece of this module's evidence in prose a domain expert
        can evaluate without knowing the method's internals."""
```

`explain()` is mandatory, and it is the interpretability principle made enforceable. A module that cannot articulate its own output in reviewable terms does not belong in the framework. This rules out dropping in a deep net that emits only a weight vector — not because prediction is unwelcome, but because an unexplainable result cannot enter synthesis.

## 2. What flows in: `GraphSlice` and `RunContext`

A module never reaches for the store itself. It receives a `GraphSlice` — a materialized, immutable extract described in `knowledge-graph.md` §5 — carrying the panel data, the subgraph, the indicator metadata (units, layer, identity relationships), and the dataset version hash.

`RunContext` carries the seed, the compute budget, the output directory, and the run ID. Determinism is a hard requirement: same slice + same context ⇒ same result. Every stochastic component takes its seed from here. Without this, reproducibility claims are hollow and validation cannot distinguish a real effect from a lucky search.

## 3. What flows out: `Evidence`

```python
@dataclass(frozen=True)
class Evidence:
    kind: str                       # "functional_form", "causal_edge",
                                    # "network_mechanism", "posterior",
                                    # "structural_break", "prior_literature", ...
    claim: str                      # Human-readable, self-contained
    subject: tuple[IndicatorId, ...]# Indicators the claim is about
    support: float                  # Module-internal strength, in [0, 1]
    direction: Direction | None     # POSITIVE / NEGATIVE / NONMONOTONIC / NONE
    scope: Scope                    # Countries, years, layers it applies to
    detail: Mapping[str, Any]       # Module-specific payload
    provenance: RunProvenance       # Module name+version, dataset hash, seed
    caveats: tuple[str, ...]        # Known threats to this specific evidence
```

Three fields carry the design's weight:

**`support` is deliberately not a p-value.** It is a module-internal, comparable-within-module strength score. Modules measure fundamentally different things — a symbolic regression R² and a conditional-independence test statistic are not on one scale, and pretending otherwise by forcing a common p-value would manufacture false precision. Synthesis combines evidence by *agreement across independent methods*, not by averaging incomparable numbers.

**`caveats` is not optional decoration.** A module states the threats to its own evidence: "series are non-stationary and not cointegrated", "n=14 countries after listwise deletion", "assumes no unobserved confounders". These propagate into the final report. A module that never emits caveats is under suspicion.

**`detail` is the escape hatch that keeps the interface small.** A causal edge's conditioning set, an SR expression's tree, a posterior's samples — all module-specific, none forced into the common shape.

## 4. Candidates and hypotheses

A module emits `Evidence`. Evidence about a *relationship* may be assembled into a `CandidateRelationship`, and only after surviving validation does a candidate become a `Hypothesis`. These are distinct types, and the promotion path is one-directional:

```
Evidence ──(assembly)──> CandidateRelationship ──(validation gauntlet)──> Hypothesis ──(researcher review)──> reported
```

The falsifiability principle is enforced at the type level:

```python
@dataclass(frozen=True)
class Hypothesis:
    statement: str
    supporting: tuple[Evidence, ...]
    validation: ValidationRecord        # Required. See validation.md
    refutation_condition: str           # Required and non-empty.
    scope: Scope
    searched_alternatives: int          # Multiple-comparisons context

    def __post_init__(self):
        if not self.refutation_condition.strip():
            raise ValueError(
                "A hypothesis without a stated refutation condition is not a "
                "scientific claim."
            )
```

`refutation_condition` states what observation would kill the hypothesis — "fails to hold in countries with capital controls", "reverses sign post-2008". `searched_alternatives` travels with the hypothesis permanently, because a relationship selected from 10^6 candidates and one selected from 10 are not comparable, and the number must never be separable from the claim.

## 5. Designing for the modules not yet built

The interface was checked against every planned module. Each is sketched below with the evidence it emits and the strain it puts on the contract — this is the test of whether the abstraction holds.

**Causal discovery** (PC, FCI, LiNGAM, Granger). Emits `causal_edge` evidence: a directed or undirected relationship with its conditioning set in `detail`, and assumption caveats. Natural fit — the panel structure it needs is the same one SR needs.

**Network analysis.** Dual role. It emits `network_mechanism` evidence ("this correlation is mediated by trade adjacency"), and it *writes derived indicators back into the graph* — centrality, community, upstreamness — which then become candidate variables for every other module. That write-back path is the one case where a module produces graph content rather than only evidence; it is explicitly allowed, versioned as a derived indicator with provenance naming the producing module.

**Bayesian modeling.** Emits `posterior` evidence, with the model specification and diagnostics in `detail`. Strains `support`, which is why `support` is defined as module-internal: a posterior probability and an R² should never be averaged.

**Agent-based simulation.** The awkward one, and the reason the contract does not assume every module reads a fixed panel and emits a statistic. An ABM consumes *calibration targets* and produces *simulated trajectories*; its evidence kind is `mechanism_plausibility` — whether a proposed mechanism can reproduce observed patterns. The `DataRequirement` type must therefore express calibration targets, not just variable lists. Noted here so it is designed for from the start rather than bolted on.

**Time-series and structural breaks.** Emits `structural_break` and `cointegration` evidence. Feeds validation directly: a structural break inside a hypothesis's claimed period is a caveat that must attach to that hypothesis.

**Literature retrieval.** Emits `prior_literature` evidence — whether a candidate is already known, contradicts published findings, or is genuinely novel. Its `support` means "strength of prior evidence", not "strength of our finding", and synthesis treats it separately: a candidate contradicting well-established results is not thereby wrong, but the conflict must surface in the report.

**Automated robustness testing.** Not a module. It is the validation gauntlet operating *on* candidates, and is specified in `validation.md`.

## 6. Registration and orchestration

Modules register by name in a registry (entry points, so third-party modules are possible without forking). The orchestrator resolves requirements, fetches each distinct slice once, runs modules — parallel where independent — and collects evidence into a run-scoped ledger.

Failure is isolated: a module that raises is recorded as failed with its traceback, and the run continues. Partial evidence with an honest gap beats a lost run, and a silently missing module would be worse than either.

Ordering constraint: modules that write derived indicators (network analysis) must run before modules that would consume them. The registry declares this with a `produces_indicators` flag rather than hard-coded ordering.

## 7. Open questions

- **Evidence conflict.** When two modules contradict — SR finds a strong relationship, causal discovery finds no edge — synthesis must present the conflict rather than resolve it silently. The presentation format is unspecified pending the first real case.
- **Cross-module weighting in synthesis.** Deliberately deferred. Any weighting scheme invented before seeing real multi-module output would be arbitrary; the initial synthesis reports agreement and disagreement without a combined score.
- **Compute budget enforcement.** `RunContext` carries a budget, but whether modules self-limit or the orchestrator enforces hard timeouts is undecided. Relevant once ABM and large SR searches coexist in one run.
