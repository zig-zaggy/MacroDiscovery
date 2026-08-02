# Spec: Hypothesis engine (symbolic regression)

**Status:** design · **Depends on:** `module-contract.md`, `data-model.md` · **Implements:** `AnalyticalModule`

Symbolic regression is intentionally the first analytical module — not the only one. It is first because it directly serves the interpretability principle: it returns an equation a person can read, argue with, and test, rather than a fitted weight vector.

This module implements `AnalyticalModule` and holds no privileged position. Its output is evidence of kind `functional_form`, weighted in synthesis alongside causal, network, and Bayesian evidence.

## 1. What it does

Given a target indicator and a candidate variable set from a `GraphSlice`, search the space of closed-form expressions for compact expressions that fit well, subject to hard constraints on dimensional coherence and definitional independence. Emit surviving expressions as `Evidence`, each carrying its complexity, fit, the size of the search that produced it, and its caveats.

What it explicitly does *not* do: claim the discovered form is causal, or that it is *the* relationship. It produces candidates for investigation.

## 2. Backend abstraction

SR backends differ in search strategy, licensing, and installation burden. The module defines an interface and treats every backend as swappable:

```python
class SymbolicRegressionBackend(Protocol):
    name: str
    def available(self) -> bool: ...
    def search(self, X, y, spec: SearchSpec, seed: int) -> list[Expression]: ...
```

`SearchSpec` carries the operator set, complexity ceiling, population/iteration budget, and dimensional constraints. `Expression` is a backend-independent parsed tree — **not** a backend-native object — so downstream code (dimensional checking, identity filtering, serialization, validation) never depends on which backend ran. Backends translate to this common tree on the way out.

**PySR is the first and default backend.** It is the strongest interpretable SR implementation available, and its multi-objective search over the accuracy/complexity Pareto front matches what this project wants: not the best-fitting expression, but the *simplest expression that fits well enough*. Its Julia dependency is real friction, so it is an optional extra (`pip install macrodiscovery[pysr]`) and the core package installs without it.

Planned alongside it:

- **gplearn** — pure Python, no Julia, weaker search. The fallback that keeps the framework runnable in constrained environments and in CI.
- **A trivial reference backend** — exhaustive search over a tiny expression grammar. Not for research use; it makes the module's tests fast, deterministic, and dependency-free, and it verifies the interface is genuinely backend-independent.

Backend identity and version are recorded in every result's provenance. See [ADR-0003](../adr/0003-symbolic-regression-backend.md).

## 3. Variable selection

Handing an SR engine 1,500 indicators produces overfitting and unreadable expressions. Selection is deliberate, and the strategy is recorded as part of the result:

- **Theory-guided** — the researcher names the candidate set. Preferred, and the default for serious work.
- **Layer-scoped** — all indicators in named layers, which biases toward cross-layer relationships worth investigating.
- **Screened** — a pre-filter (mutual information, correlation) reduces a large set to a tractable one. Convenient and dangerous: screening on the same data used for fitting inflates apparent significance, so the screening step counts toward `searched_alternatives` and the module records that it was used.

## 4. Handling the panel structure

Macro data is a panel, and SR engines assume i.i.d. rows. Ignoring that produces spurious results at scale. The module addresses it explicitly rather than hoping:

**Non-stationarity.** Most macro series trend, and trending series correlate with each other regardless of any relationship. The module supports fitting on levels, differences, growth rates, or within-transformed data, and the transform is part of the result. Fitting on levels without a cointegration check earns an automatic caveat.

**Cross-sectional dependence.** Countries are not independent — a global shock moves everything. Standard errors that assume independence are wrong, and the validation gauntlet's country-block holdout addresses this directly.

**Unbalanced panels.** Which countries survive listwise deletion is not random; they are the rich, well-measured ones. The panel's extraction record carries this and it propagates into caveats.

**Fixed effects.** Country-level unobservables can drive apparent relationships. Within-transformation is supported, with the caveat that it removes exactly the cross-country variation that some questions are about. The choice is the researcher's; the record states which was made.

## 5. Filtering: what gets rejected before fit is considered

This is where the "mechanistic hypotheses over curve fitting" principle becomes executable. Three filters run *before* fit quality matters, because a filter that runs after fit is a filter that a spectacular-looking result will be argued past.

**Dimensional coherence.** Every candidate expression is checked against indicator dimensions from the registry. Adding a currency amount to a percentage, or exponentiating a dimensioned quantity, is rejected outright. Where the backend supports dimensional constraints natively (PySR does), they are pushed into the search so the space is never explored; otherwise they are applied as a post-filter.

**Definitional identity.** Candidates implied by accounting identities are excluded using the registry's `identities` field. Rediscovering `Y = C + I + G + NX` with R² = 0.999 is a null result that looks like a triumph, and it is the single most likely first "discovery" this system would otherwise produce.

**Circularity through derived indicators.** A derived indicator must not be used to predict its own inputs. The registry's `derived_from` field makes this checkable, and network-derived variables make it a live risk.

## 6. Ranking

Surviving expressions are ranked on: Pareto position on accuracy versus complexity (never accuracy alone — the simplest adequate expression is the goal); out-of-sample performance on held-out countries and periods, weighted above in-sample fit; cross-layer span, since a relationship linking physical and monetary layers is more theoretically provocative than one within a layer; and stability of the recovered form across bootstrap resamples, since a form that changes shape under resampling is an artifact of the sample.

In-sample fit is a **screening statistic only**. It never appears as the headline number in a report.

## 7. Output

Each surviving expression becomes `Evidence` with `kind="functional_form"`, carrying the expression in readable and serialized form, complexity, in-sample fit (marked as screening), Pareto position, the transform applied, and the total expressions evaluated.

That last number matters enough to be structural: `searched_alternatives` propagates to any `Hypothesis` built from this evidence and can never be separated from it. A relationship selected from 10^7 candidates is a different epistemic object from one selected from 10, and reporting the first without its search size would be the most misleading thing this system could do.

`explain()` renders the expression in prose with its variables named in full, its units stated, its scope, and its caveats — reviewable by an economist who has never read the code.

## 8. Open questions

- **Multi-objective selection across countries.** Whether to fit one global expression, per-country expressions, or a hierarchical form with shared structure and varying constants. The last is most interesting and least supported by existing backends.
- **Lag structure.** Macro relationships are dynamic. Whether lagged variables enter as pre-constructed candidates or the search handles time explicitly is unresolved; pre-constructed lags multiply the variable count fast.
- **Units for ratios of ratios.** Dimensional analysis on indicators that are themselves ratios (debt-to-GDP) needs care to avoid rejecting legitimate candidates.
