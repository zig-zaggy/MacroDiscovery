# Spec: Validation gauntlet

**Status:** design · **Depends on:** `module-contract.md` · **Consumed by:** `synthesis`

Scientific credibility comes from surviving repeated attempts at falsification. This spec defines those attempts.

The gauntlet is **mandatory and automatic**. A `CandidateRelationship` cannot become a `Hypothesis` without a `ValidationRecord`, and the type system enforces it (`module-contract.md` §4). There is no path that reports a candidate on the strength of its discovery fit alone, because that path is exactly how a computational discovery framework becomes a spurious-correlation generator.

Validation is not a module. It operates *on* candidates produced by modules, and it re-queries the graph independently.

## 1. The tests

Every candidate faces all seven. Each returns a structured result, not a pass/fail verdict — the researcher sees the full record.

### Out-of-country validation

Fit on one set of countries, test on countries never seen during discovery. Held-out countries are selected in **blocks by economic similarity**, not at random. Random holdout leaks: if Germany is in training and France in test, their correlated shocks and shared institutions make the test far easier than it looks. Blocking by region, income group, or currency regime forces the relationship to generalize across genuinely different economies.

Reported per block, never averaged into one number. A relationship holding across advanced economies and failing across developing ones has told you something specific, and an average would hide it.

### Out-of-time validation

Fit on an early period, test on a later one. Always forward in time, never random year holdout — random holdout over years leaks trend information catastrophically, and a model that "predicts" 1995 from 1990 and 2000 has demonstrated interpolation, not validity.

Multiple splits where data allows, so the result reveals whether performance degrades gradually with distance or collapses at a specific date. A collapse is diagnostic: it usually indicates a structural break rather than a bad relationship.

### Bootstrap stability

Resample and re-run the discovery process — not just the fit. Re-fitting a fixed form on resampled data tests coefficient stability; **re-running discovery** tests whether the form itself is a stable feature of the data or an artifact of one sample. The second is the question that matters, and it is much more expensive, which is why it is specified explicitly rather than left to a convenient shortcut.

Block bootstrap for time series, country-level resampling for the cross-section. Reports how often the same functional form is recovered.

### Alternative data sources

Re-test using a different source for the same concepts where one exists — World Bank against OWID for emissions, IMF against World Bank for fiscal aggregates. Cross-source disagreement is exactly why `source_mappings` retains multiple sources per canonical indicator (`data-model.md` §4).

A relationship that holds only with one source's methodology is a finding about that methodology. This test catches a whole class of artifacts that every other test on this list would miss, because every other test reuses the same numbers.

### Placebo and permutation tests

Permute the target across entities or shuffle within-country time series, then re-run the *entire discovery process*. This gives an empirical null distribution for "best fit achievable by a search of this size on data with this dependence structure" — which is the correct benchmark, and typically far higher than analytical nulls suggest.

The core defense against multiple comparisons. A candidate whose fit is unremarkable against the permutation null is reported as such regardless of how impressive its R² looks in isolation. Expensive — it re-runs the search many times — and non-negotiable.

Placebo variants: relationships claimed to operate through a specific channel are re-tested on entities where that channel is absent (a trade-mediated mechanism tested on near-autarkic economies).

### Benchmark model comparison

Compare against standard macroeconomic models and simple baselines: a Cobb-Douglas production function, an AR(1), a random walk, a linear model on the same variables. Many macro series are near-random-walks that any smooth function tracks well.

The question is not "does it fit?" but "does it beat what we already had?" A discovered relationship that fails to outperform an AR(1) has not earned attention, however elegant its form.

### Expert interpretation

Structured researcher review, recorded in the same `ValidationRecord` as the computational tests. The human-in-the-loop principle: the system's automated tests are necessary and not sufficient. The reviewer records whether the relationship is theoretically plausible, already known, contradicted by literature, or mechanistically implausible despite surviving every statistical test — a judgment no automated test makes.

## 2. `ValidationRecord`

```python
@dataclass(frozen=True)
class ValidationRecord:
    candidate: CandidateRelationship
    results: Mapping[TestName, TestResult]   # All seven; absence is a failure state
    dataset_version: str
    code_version: str
    seed: int
    completed_at: datetime
```

`TestResult` carries the metric, the comparison baseline, the null distribution where one applies, and a plain-language summary. There is no aggregate "validation score" — deliberately. A single number would be gamed by whichever test is cheapest to pass, and it would hide the pattern of which tests a candidate failed, which is the informative part.

## 3. Interpreting failure

A failed test is not automatic rejection; it is characterization, and the pattern of failure is diagnostic:

- Fails out-of-time but passes out-of-country → likely a structural break. Ask the time-series module.
- Fails out-of-country but passes out-of-time → the relationship is conditional on something country-specific. That condition may be the actual finding.
- Fails the permutation test → the fit is within what a search of this size finds in noise. This one *is* fatal.
- Fails alternative-source → a measurement artifact, not an economic relationship.
- Passes everything but fails expert review → most interesting case. Either the expert is wrong or there is an unmodeled confounder. Recorded, not resolved.

The report presents the full pattern. Candidates that fail the permutation test are not shown as candidates at all — that test is the floor.

## 4. Time-series-specific requirements

Macro data violates i.i.d. assumptions in ways that make naive validation actively misleading:

**Cointegration checking.** Two I(1) series can appear strongly related with no relationship at all — the classic spurious regression. Any candidate fit on levels gets a cointegration test, and a non-cointegrated levels relationship is flagged prominently regardless of fit.

**Structural breaks.** Breaks within the claimed period attach as caveats. The time-series module supplies these.

**Serial correlation.** Standard errors ignoring it are wrong. Where inference statistics are reported, they use HAC-type corrections, and the correction used is recorded.

## 5. Cost

The gauntlet is more expensive than discovery, often by an order of magnitude — permutation testing and bootstrap-with-rediscovery both re-run the search many times.

This is the correct allocation. Cheap discovery plus expensive validation is the right ratio for a framework whose central risk is confident nonsense; the reverse would make it a spurious-correlation generator with good ergonomics. Compute budget is a `RunContext` parameter, and where a budget forces reduced permutation counts, the reduction is recorded in the `TestResult` so no one mistakes a truncated test for a full one.

## 6. Open questions

- **Permutation count under budget.** How few permutations still give a usable null. Needs empirical work on real runs.
- **Holdout block definition.** Region, income group, and currency regime all defensible; probably run several and report each.
- **Validating non-relationship evidence.** The seven tests are written for relationship candidates. What validation means for an ABM's mechanism-plausibility evidence is unresolved and needs its own design.
