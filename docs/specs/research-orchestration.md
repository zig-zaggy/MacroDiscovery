# Spec: Research orchestration

**Status:** design · **Depends on:** `module-contract.md`, `validation.md` · **Consumed by:** the CLI and any AI-driven research interface

The platform runs in two modes, and both are first-class:

- **Exploratory mode** — no question required. Sweep the graph, search for relationships, validate them, report what survives. This is what runs from Phase 2 onward, it is useful on its own, and it works unattended.
- **Question-driven mode** (§3 onward) — a researcher poses a question and the platform orchestrates every module to generate and rank competing explanations. The ambitious target described in §3–§10; later, and built on exactly the same machinery.

The relationship between them is deliberate: question-driven mode is exploratory mode with a scope filter, a premise test, and a synthesis stage on top. Everything the first mode builds — the module contract, the evidence ledger, the validation gauntlet, the ranking axes — is what the second mode orchestrates. Neither is a rewrite of the other.

## 1. Exploratory mode

The default. No question, no researcher in the loop during the run:

```
  Graph slice (scoped by layer, entity set, period)
        │
        ├──> Network analysis ──> derived indicators written back
        │              │
        │              v
        ├──> Symbolic regression over the candidate variable set
        │              │
        │              v
        ├──> Structural break detection ──> caveats
        │              │
        │              v
        └──────> Candidate relationships
                       │
                       v
              Validation gauntlet (every candidate, mandatory)
                       │
                       v
              Survivors, ranked and reported
```

The scope is a parameter: all layers or a chosen few, all countries or a block, the full period or a window. A researcher can sweep broadly and see what emerges, or narrow to a corner of the graph they care about.

Three properties make this mode more than a correlation dredge:

**The gauntlet is the same one.** Exploratory candidates face every test in `validation.md` — permutation nulls, out-of-country and out-of-time holdout, alternative sources. A sweep produces vastly more candidates than a targeted question does, so the multiple-comparisons accounting matters more here, not less. `searched_alternatives` in this mode is large, and the report says so prominently.

**Filters run before fit.** Dimensional coherence and definitional-identity exclusion (`hypothesis-engine.md` §5) keep the sweep from rediscovering accounting identities, which would otherwise dominate any unguided search.

**Output is ranked candidates, not findings.** The same four axes as §7, minus novelty where no literature search ran. A researcher reviews the survivors.

Exploratory mode runs unattended — on a schedule, over a new data vintage, or across a layer pair nobody has examined. Its natural output is a queue of candidates worth a researcher's attention, and it is genuinely useful long before any question-answering exists.

## 2. Why both modes share one design

A sweep that surfaces an interesting candidate raises a question; a question narrows to a scoped sweep. Concretely: exploratory mode is question-driven mode with `ResearchQuestion = None`, the premise test skipped, and the module set fixed rather than selected by framing. Every type below — `Evidence`, `CandidateRelationship`, `Hypothesis`, `ValidationRecord`, the ranking axes — is shared.

The rest of this spec describes the question-driven mode, since it is the more demanding of the two and therefore the one the interfaces must be checked against.

## 3. The question-driven target

A researcher asks:

> "Why has productivity growth slowed since 2005?"

The platform does not fit a regression. It:

1. Searches relevant datasets and assembles the data needed to address the question.
2. Builds a country/sector network from trade, supply-chain, and investment edges.
3. Performs symbolic regression to find candidate functional forms.
4. Performs causal discovery to find directed structure.
5. Identifies structural breaks — critical here, since "since 2005" is itself a claim about a break.
6. Searches the literature for what is already known and already contested.
7. Generates **competing hypotheses** — plural, deliberately.
8. Ranks them by predictive ability, robustness, theoretical plausibility, and novelty.

The output is not an answer. It is a structured, evidenced, ranked set of competing explanations, each with its supporting evidence, its validation record, its literature context, and the specific observation that would refute it — handed to a researcher who decides what to pursue.

This is closer to an AI scientist than an ML pipeline. The distinction that matters: an ML pipeline optimizes a metric; a scientist generates rival explanations and tries to kill them. The architecture is built for the second.

## 4. From question to plan

A `ResearchQuestion` must be decomposed into something executable. The decomposition is itself recorded and reviewable, because a hidden decomposition is an unexamined assumption about what the question means.

```python
@dataclass(frozen=True)
class ResearchQuestion:
    text: str                        # The researcher's question, verbatim
    target: IndicatorId | None       # Resolved primary outcome
    scope: Scope                     # Entities, periods, layers in play
    claimed_change: Change | None    # "slowed since 2005" — a testable premise
    framing: QuestionFraming         # WHY / WHETHER / HOW_MUCH / WHAT_IF
```

Three things happen at decomposition, and each guards a failure mode:

**The premise is tested first.** "Why has productivity growth slowed since 2005?" presupposes a slowdown starting around 2005. Before explaining anything, the platform tests that premise — measuring the change, locating breaks, checking whether the date holds across countries and productivity measures. If the premise is weak or the break is elsewhere, that is the finding, and it is reported ahead of any explanation. A system that dutifully explains a phenomenon that did not happen is worse than useless, and this is where an eager AI research assistant most naturally fails.

**The target is resolved explicitly.** "Productivity" is labor productivity, multifactor productivity, or output per hour — different indicators with different data and different literatures. Ambiguity is surfaced to the researcher rather than silently resolved. Where several readings are defensible, the platform can run them all and report where conclusions diverge, which is often itself informative.

**Framing selects the module set.** A WHY question needs causal discovery and mechanism evidence. A HOW_MUCH question needs estimation and uncertainty. A WHAT_IF question needs simulation. Running everything always is wasteful and produces noise that dilutes the report.

**Decomposition is structured before it is natural-language.** Through Phase 5 a `ResearchQuestion` is constructed explicitly by the researcher — target indicator, scope, claimed change, framing — with no language model involved. Natural-language decomposition arrives in Phase 6 ([ADR-0007](../adr/0007-computation-before-language.md)) as a *proposal the researcher inspects and amends*, labeled as AI-generated and never silently authoritative.

This is where the human-in-the-loop principle binds hardest, and it is the strongest argument for that ordering: decomposition determines everything downstream, so an unreviewed decomposition is an unreviewed conclusion. Building the structured path first means the natural-language layer has an explicit object to produce and be checked against, rather than being the only representation of what the question meant.

## 5. The execution plan

Decomposition yields a DAG of module runs, ordered by dependency:

```
  Premise test (structural breaks: is there a 2005 slowdown, and where?)
        │
        ├──> Data assembly (which layers, which indicators, which entities)
        │         │
        │         ├──> Network construction ──> derived indicators written back
        │         │                                      │
        │         ├──────────────────────────────────────┤
        │         v                                      v
        │   Symbolic regression                  Causal discovery
        │         │                                      │
        │         └──────────────┬───────────────────────┘
        │                        v
        └────────────────> Evidence ledger <──── Literature retrieval
                                 │
                                 v
                    Competing hypothesis generation
                                 │
                                 v
                        Validation gauntlet (each hypothesis)
                                 │
                                 v
                          Ranking and report
```

Ordering constraints are real, not stylistic: network analysis writes derived indicators that symbolic regression consumes as candidate variables (`knowledge-graph.md` §6), so it must precede SR. Structural breaks must precede everything, because a break inside the analysis window invalidates any relationship fitted across it.

Modules that are independent run in parallel. A module that fails is recorded as failed and the run continues with an explicit gap in the report — a missing perspective stated plainly is recoverable; a silently absent one corrupts the conclusion.

## 6. Competing hypotheses

The central output type, and the reason this is not an ML pipeline.

For the productivity question, the platform should surface rival explanations — measurement error in intangibles, diffusion slowdown from leading firms, declining research productivity, capital misallocation, energy and materials constraints, demographic composition — each assembled from evidence across modules, each with a distinct refutation condition.

```python
@dataclass(frozen=True)
class CompetingHypothesisSet:
    question: ResearchQuestion
    premise_test: TestResult              # Does the question's premise hold?
    hypotheses: tuple[RankedHypothesis, ...]
    conflicts: tuple[EvidenceConflict, ...]   # Where modules disagree
    gaps: tuple[str, ...]                 # What could not be tested, and why
    provenance: RunProvenance
```

Three requirements distinguish this from a ranked list of regressions:

**Hypotheses must be genuinely rival**, not variations of one idea. A set of five reparameterizations of the same mechanism is one hypothesis wearing five hats, and it creates a false sense of having considered alternatives. Generation deliberately spans mechanisms — drawing on literature retrieval to ensure known rival explanations are represented even when the data does not favor them.

**Conflicts are preserved, not resolved.** When symbolic regression finds a strong relationship and causal discovery finds no edge, that disagreement is the most informative thing in the report. Averaging it away destroys exactly the signal a researcher needs.

**Gaps are stated.** "No data on intangible investment before 1995 for most countries, so that hypothesis could not be tested on the full period" is a first-class output. A hypothesis that ranks low because it could not be tested must never be confused with one that ranks low because it failed.

**How hypotheses are generated (Phase 5).** By template from evidence patterns, and from literature retrieval — not written by a language model. A recurring evidence pattern (an SR functional form plus a causal edge plus a network mechanism over the same indicators) instantiates a hypothesis template; literature retrieval contributes known rival explanations so the set spans mechanisms the data alone would not suggest. The result is terse and structured rather than eloquent, and it is complete: every axis computed, every claim traceable. Prose rendering arrives in Phase 6 as a presentation layer over this, never as its source ([ADR-0007](../adr/0007-computation-before-language.md)).

## 7. Ranking

Four axes, reported **separately and never collapsed into one score**:

**Predictive ability.** Out-of-sample performance against held-out countries and periods, benchmarked against standard models (`validation.md`). Measures whether the hypothesis earns attention over what we already had.

**Robustness.** Position in the validation gauntlet — which tests survived, which failed, the pattern of failure. A hypothesis passing six tests and failing the permutation test is not "86% robust"; it is refuted, and only an unaggregated view shows that.

**Theoretical plausibility.** Mechanistic coherence — dimensional consistency, sign agreement with established theory, whether a plausible causal channel exists — plus expert review. Partly computed, partly human, and the two are labeled separately.

**Novelty.** From literature retrieval: is this already established, contested, or genuinely new? Novelty is *not* a virtue on its own. A novel hypothesis with weak robustness is a curiosity; a well-established hypothesis confirmed by independent methods is a validation of the platform. The axis exists to inform, not to reward surprise — and this is worth stating explicitly, because a system that optimizes for novelty will reliably manufacture it.

No weighted total. Any weighting encodes a research priority that belongs to the researcher, not the tool, and a single number would let a hypothesis with spectacular fit and no plausibility rise to the top. The report shows all four, and where the ordering is unstable across axes, it says so.

## 8. Report

The output is a document a researcher can act on and a reviewer can audit: the question and how it was decomposed; the premise test result up front; each hypothesis with its statement, refutation condition, supporting evidence per module, validation record, and four-axis ranking; conflicts between modules; gaps; and full provenance — dataset version, code version, module versions, seeds, and search sizes.

Every claim in the report links back to the evidence and the observations behind it.

Through Phase 5 the report is entirely computed — structured, terse, and complete. Phase 6 adds prose rendering over it, and three constraints hold then: every generated claim links to specific evidence, unlinked claims are mechanically detectable, and generated text is visually distinct from computed results. A reader must always be able to tell which parts are measurements and which are language. Building the computed report first is what makes that check possible — there is a complete record to check the prose against.

## 9. Why this shapes the earlier phases

Working backward from this target explains several choices in the other specs that would otherwise look like over-engineering:

- `Evidence` carries `caveats` and module-internal `support` because synthesis compares across incommensurable methods (`module-contract.md` §3).
- `Hypothesis` requires a refutation condition because competing hypotheses are only comparable if each can fail (`module-contract.md` §4).
- `searched_alternatives` is structural because a ranking that ignores search size ranks noise.
- The graph is canonical because network position must be a shared variable, not a per-module recomputation.
- Provenance reaches every observation because a v5.0 report is auditable only if every number in it is.

None of these are needed for a single regression. All are needed for this.

## 10. Open questions

- **Hypothesis template design.** Which evidence patterns instantiate which hypothesis templates, and how to guarantee the generated set spans genuinely rival mechanisms rather than reparameterizations of one. The central unresolved question for Phase 5.
- **Guarding against plausible fabrication (Phase 6).** An LLM synthesizing evidence will produce fluent, confident text whether or not the evidence supports it. Deferring this layer to last ([ADR-0007](../adr/0007-computation-before-language.md)) makes the guard tractable — generated prose can be checked against a complete computed record — but the detection mechanism for unlinked claims still needs designing before Phase 6 begins, not during it.
- **Question scope limits.** Some questions are unanswerable with available data. The platform should decline rather than produce a weak answer, and the decline criteria are undefined.
- **Interactive refinement.** The researcher will want to challenge a decomposition and re-run. Whether that is a new run or a mutation of an existing one affects how runs are stored and compared.
