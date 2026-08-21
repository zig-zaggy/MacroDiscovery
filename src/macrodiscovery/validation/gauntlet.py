"""The validation gauntlet.

Scientific credibility comes from surviving repeated attempts at falsification.
This is those attempts.

The gauntlet is mandatory: a `CandidateRelationship` cannot become a
`Hypothesis` without a `ValidationRecord`, and the type system enforces it.
There is no path that reports a candidate on the strength of its discovery fit
alone, because that path is exactly how a computational discovery framework
becomes a spurious-correlation generator.

Validation is not a module. It operates *on* candidates and re-queries the data
independently.

See `docs/specs/validation.md`.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import Enum

import numpy as np
import pandas as pd

from ..modules.base import (
    CandidateRelationship,
    Evidence,
    GraphSlice,
    Hypothesis,
    Transform,
)
from ..modules.symbolic.expression import Node, fit_affine, r_squared


class Outcome(Enum):
    PASSED = "passed"
    FAILED = "failed"
    INCONCLUSIVE = "inconclusive"  # Not enough data to run the test
    SKIPPED = "skipped"


@dataclass(frozen=True, slots=True)
class TestResult:
    """One falsification attempt.

    Carries its baseline and null alongside the metric: a number without the
    thing it was compared against is not interpretable.
    """

    name: str
    outcome: Outcome
    metric: float | None
    baseline: float | None
    summary: str
    detail: dict[str, object] = field(default_factory=dict)

    def __str__(self) -> str:
        m = f"{self.metric:.4f}" if self.metric is not None else "—"
        return f"{self.name:24} {self.outcome.value:13} {m:>10}  {self.summary}"


@dataclass
class ValidationRecord:
    """The full record. Deliberately has no aggregate score.

    A single number would be gamed by whichever test is cheapest to pass, and
    it would hide the *pattern* of failures, which is the informative part.
    """

    candidate: CandidateRelationship
    results: dict[str, TestResult] = field(default_factory=dict)
    dataset_version: str = ""
    code_version: str = ""
    seed: int = 0
    completed_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    seconds: float = 0.0

    @property
    def fatal_failure(self) -> str | None:
        """Why this candidate cannot be promoted, or None.

        Three disqualifying conditions, each for a distinct reason:

        * **Permutation.** The floor. A fit no better than what a search of
          this size finds in noise is not a weak result -- it is no result.
        * **No generalisation.** Failing both out-of-country and out-of-time
          means the relationship holds only where it was fitted. That is a
          description of a sample, not a hypothesis about economies.
        * **Beaten by a baseline.** A candidate that loses to a random walk
          has not earned attention, however elegant its form.

        Failing a single generalisation test is NOT fatal: `diagnosis()`
        explains why that pattern is informative rather than disqualifying.
        """
        perm = self.results.get("permutation")
        if perm and perm.outcome is Outcome.FAILED:
            return "fit is within what a search of this size achieves on permuted data"

        f = set(self.failed)
        if {"out_of_country", "out_of_time"} <= f:
            return (
                "fails on both held-out countries and held-out periods: it "
                "describes the sample it was fitted on, not a general relationship"
            )
        # One holdout failed and the other could not run: the candidate
        # failed the only generalisation test available to it, and an absent
        # test must never count in its favour. (Discovered the honest way: a
        # sweep promoted candidates with out_of_country at R2=-0.47 because
        # sparse data made out_of_time inconclusive.)
        holdouts = [self.results.get("out_of_country"), self.results.get("out_of_time")]
        ran = [h for h in holdouts if h is not None and h.outcome in
               {Outcome.PASSED, Outcome.FAILED}]
        if ran and all(h.outcome is Outcome.FAILED for h in ran) and len(ran) < 2:
            return (
                "failed the only generalisation test that could run; the "
                "other was inconclusive, and an absent test is not a passed one"
            )
        bench = self.results.get("benchmark")
        if bench and bench.outcome is Outcome.FAILED:
            return (
                f"does not beat the best simple baseline "
                f"({bench.baseline:.3f} vs {bench.metric:.3f})"
                if bench.baseline is not None and bench.metric is not None
                else "does not beat a simple baseline"
            )
        return None

    @property
    def passed(self) -> list[str]:
        return sorted(k for k, v in self.results.items() if v.outcome is Outcome.PASSED)

    @property
    def failed(self) -> list[str]:
        return sorted(k for k, v in self.results.items() if v.outcome is Outcome.FAILED)

    def diagnosis(self) -> str:
        """What the *pattern* of failures suggests.

        The pattern is diagnostic in a way individual results are not: failing
        out-of-time but passing out-of-country points at a structural break,
        while the reverse points at a country-specific condition that may be
        the actual finding.
        """
        f = set(self.failed)
        if "permutation" in f:
            return "REFUTED: indistinguishable from noise given the search size"
        if "out_of_time" in f and "out_of_country" not in f:
            return "likely a structural break; ask the time-series module"
        if "out_of_country" in f and "out_of_time" not in f:
            return "conditional on something country-specific; that condition may be the finding"
        if "alternative_source" in f:
            return "likely a measurement artefact rather than an economic relationship"
        if "benchmark" in f:
            return "does not beat a simple baseline; has not earned attention"
        if not f:
            return "survived every test attempted"
        return f"failed: {', '.join(sorted(f))}"

    def summary(self) -> str:
        return (
            f"{len(self.passed)} passed, {len(self.failed)} failed, "
            f"{len(self.results)} attempted — {self.diagnosis()}"
        )


# --- helpers ----------------------------------------------------------


def _evaluate(
    tree: Node,
    frame: pd.DataFrame,
    variables: Sequence[str],
    coefficients: tuple[float, float] = (1.0, 0.0),
) -> np.ndarray:
    """Evaluate a candidate, applying its fitted scale and offset.

    Dropping the coefficients would score a correct structural form against a
    target on a different scale and report a wildly negative R^2 -- a false
    refutation, which is as damaging as a false discovery.
    """
    env = {v: frame[v].to_numpy(dtype=float) for v in variables if v in frame}
    a, b = coefficients
    return a * tree.evaluate(env) + b


def _score(
    tree: Node,
    frame: pd.DataFrame,
    target: str,
    variables: Sequence[str],
    coefficients: tuple[float, float] = (1.0, 0.0),
) -> float:
    if frame.empty or target not in frame:
        return float("-inf")
    try:
        pred = _evaluate(tree, frame, variables, coefficients)
    except (KeyError, ValueError):
        return float("-inf")
    return r_squared(pred, frame[target].to_numpy(dtype=float))


def _raw_predict(tree: Node, frame: pd.DataFrame, variables: Sequence[str]) -> np.ndarray:
    """The structural prediction, before any affine coefficients."""
    env = {v: frame[v].to_numpy(dtype=float) for v in variables if v in frame}
    return tree.evaluate(env)


def _refit_score(
    tree: Node,
    train: pd.DataFrame,
    test: pd.DataFrame,
    target: str,
    variables: Sequence[str],
) -> float:
    """Fit the affine coefficients on `train` only, score on `test`.

    This is the difference between a holdout and a subset. Discovery fits the
    scale and offset on the full panel; scoring those same coefficients on a
    block of that panel is within-sample block scoring wearing a holdout's
    name. Refitting on the complement is what makes "held out" true -- with
    the honest residual that the FORM was still selected in-sample, which only
    re-running discovery per fold would remove.
    """
    if train.empty or test.empty:
        return float("-inf")
    try:
        train_pred = _raw_predict(tree, train, variables)
        test_pred = _raw_predict(tree, test, variables)
    except (KeyError, ValueError):
        return float("-inf")
    _, (slope, intercept) = fit_affine(train_pred, train[target].to_numpy(dtype=float))
    return r_squared(
        slope * test_pred + intercept, test[target].to_numpy(dtype=float)
    )


# The residual limitation every generalisation test carries. Recorded in each
# TestResult rather than in prose, so it survives a screenshot.
_FORM_CAVEAT = "form selected in-sample; affine coefficients refit on train only"


def _blocks(entities: Sequence[str], k: int, seed: int) -> list[list[str]]:
    """Split entities into k blocks.

    Blocking rather than random holdout matters: if Germany trains and France
    tests, their correlated shocks and shared institutions make the test far
    easier than it looks.
    """
    rng = np.random.default_rng(seed)
    shuffled = list(entities)
    rng.shuffle(shuffled)
    return [shuffled[i::k] for i in range(k)]


# --- the tests --------------------------------------------------------


def out_of_country(
    tree: Node, panel: pd.DataFrame, target: str, variables: Sequence[str],
    *, seed: int = 0, blocks: int = 4, threshold: float = 0.05,
) -> TestResult:
    """Fit on some countries, test on countries never seen.

    Reported per block and never averaged: a relationship holding across
    advanced economies and failing across developing ones has told you
    something specific, and a mean would hide it.

    The threshold is 0.05, not 0.0: refitting on the training side means a
    relationship true for a quarter of countries and noise for the rest still
    ekes out a technically-positive held-out R^2. Explaining under 5% of
    held-out variance is generalisation in name only.
    """
    entities = sorted(set(panel.index.get_level_values("entity")))
    if len(entities) < blocks * 2:
        return TestResult("out_of_country", Outcome.INCONCLUSIVE, None, None,
                          f"only {len(entities)} entities; need at least {blocks*2}")
    scores: dict[str, float] = {}
    entity_level = panel.index.get_level_values("entity")
    for i, held in enumerate(_blocks(entities, blocks, seed)):
        if not held:
            continue
        mask = entity_level.isin(held)
        # Coefficients are refit on the countries NOT in this block. The
        # discovery-time coefficients saw every country, so scoring them on a
        # block of the same data was within-sample scoring wearing a
        # holdout's name.
        scores[f"block_{i}"] = _refit_score(
            tree, panel[~mask], panel[mask], target, variables
        )
    finite = [s for s in scores.values() if np.isfinite(s)]
    if not finite:
        return TestResult("out_of_country", Outcome.INCONCLUSIVE, None, None,
                          "no held-out block could be scored")
    worst = min(finite)
    outcome = Outcome.PASSED if worst > threshold else Outcome.FAILED
    return TestResult(
        "out_of_country", outcome, worst, threshold,
        f"worst held-out block R2={worst:.3f} across {len(finite)} blocks",
        {"per_block": scores, "note": _FORM_CAVEAT},
    )


def out_of_time(
    tree: Node, panel: pd.DataFrame, target: str, variables: Sequence[str],
    *, coefficients: tuple[float, float] = (1.0, 0.0),
    split_fraction: float = 0.7, threshold: float = 0.05,
) -> TestResult:
    """Fit early, test late. Always forward, never random year holdout.

    Random holdout over years leaks trend information catastrophically: a model
    that 'predicts' 1995 from 1990 and 2000 has demonstrated interpolation.
    """
    years = sorted(set(panel.index.get_level_values("year")))
    if len(years) < 8:
        return TestResult("out_of_time", Outcome.INCONCLUSIVE, None, None,
                          f"only {len(years)} periods; need at least 8")
    cut = years[int(len(years) * split_fraction)]
    late = panel[panel.index.get_level_values("year") >= cut]
    early = panel[panel.index.get_level_values("year") < cut]
    # Coefficients are refit on the early period only: the late period is
    # genuinely unseen, as a forecaster's would be. The early score is
    # in-sample by construction and reported as context, not evidence.
    s_late = _refit_score(tree, early, late, target, variables)
    s_early = _score(tree, early, target, variables, coefficients)
    if not np.isfinite(s_late):
        return TestResult("out_of_time", Outcome.INCONCLUSIVE, None, None,
                          "held-out period could not be scored")
    outcome = Outcome.PASSED if s_late > threshold else Outcome.FAILED
    return TestResult(
        "out_of_time", outcome, s_late, s_early,
        f"R2={s_late:.3f} on {cut}+ (vs {s_early:.3f} before)",
        {"cutoff_year": int(cut), "note": _FORM_CAVEAT},
    )


def permutation(
    tree: Node, panel: pd.DataFrame, target: str, variables: Sequence[str],
    *, n: int = 200, seed: int = 0, searched: int = 1,
) -> TestResult:
    """Break the X-y pairing and re-score, many times.

    This gives an empirical null for "best fit achievable on data with this
    dependence structure", which is the correct benchmark and typically far
    higher than analytical nulls suggest. It is the core defence against
    multiple comparisons, and the one test whose failure is disqualifying.

    The null is inflated by the search size: a candidate chosen as the best of
    N is compared against the best of N draws from the null, not a single one.
    """
    rng = np.random.default_rng(seed)
    y = panel[target].to_numpy(dtype=float)
    try:
        raw = _raw_predict(tree, panel, variables)
    except (KeyError, ValueError):
        return TestResult("permutation", Outcome.INCONCLUSIVE, None, None,
                          "candidate could not be evaluated")

    # Observed and null get identical treatment: affine coefficients are fit
    # to whichever target is being scored. Fitting them to the real target and
    # reusing them for the null would handicap the null.
    fitted, _ = fit_affine(raw, y)
    observed = r_squared(fitted, y)
    if not np.isfinite(observed):
        return TestResult("permutation", Outcome.INCONCLUSIVE, None, None,
                          "candidate could not be scored on the full panel")

    # The null permutes ENTITY LABELS, not individual rows. An i.i.d. shuffle
    # destroys each country's autocorrelation, so for trending panels it
    # produces a null near zero that almost anything beats -- two independent
    # random walks would pass it. Reassigning whole country series keeps every
    # series' internal structure intact while breaking the pairing with X,
    # which is the question actually being asked.
    entities = panel.index.get_level_values("entity")
    entity_names = sorted(set(entities))
    y_wide = pd.Series(y, index=panel.index).unstack(level="entity")
    raw_wide = pd.Series(raw, index=panel.index).unstack(level="entity")
    entity_mode = len(entity_names) >= 10 and len(y_wide) >= 3

    null = np.empty(n, dtype=float)
    if entity_mode:
        raw_flat = raw_wide.to_numpy().ravel()
        y_mat = y_wide.to_numpy()
        columns = np.arange(y_mat.shape[1])
        for i in range(n):
            y_flat = y_mat[:, rng.permutation(columns)].ravel()
            refit, _ = fit_affine(raw_flat, y_flat)
            null[i] = r_squared(refit, y_flat)
    else:
        for i in range(n):
            shuffled = rng.permutation(y)
            refit, _ = fit_affine(raw, shuffled)
            null[i] = r_squared(refit, shuffled)
    null = null[np.isfinite(null)]
    if null.size < 10:
        return TestResult("permutation", Outcome.INCONCLUSIVE, None, None,
                          "null distribution could not be constructed")

    # Bonferroni-style adjustment for the size of the search that produced this
    # candidate. Ignoring it would compare a best-of-a-million against a
    # single draw.
    effective = max(1, searched)
    quantile = float(np.clip(1.0 - 0.05 / effective, 0.5, 1.0 - 1e-9))
    critical = float(np.quantile(null, quantile))
    p_raw = float((null >= observed).mean())
    outcome = Outcome.PASSED if observed > critical else Outcome.FAILED
    return TestResult(
        "permutation", outcome, observed, critical,
        f"R2={observed:.3f} vs search-adjusted null {critical:.3f} "
        f"(raw p={p_raw:.3f}, {effective:,} candidates searched)",
        {
            "n_permutations": int(null.size),
            "raw_p": p_raw,
            "null_median": float(np.median(null)),
            "null_kind": "entity_relabel" if entity_mode else "iid_shuffle_fallback",
        },
    )


def benchmark(
    tree: Node, panel: pd.DataFrame, target: str, variables: Sequence[str],
    *, coefficients: tuple[float, float] = (1.0, 0.0),
    revision_state: str = "latest-revision",
    min_gain: float = 0.05, min_abs_gain: float = 0.005,
) -> TestResult:
    """Compare against baselines we already had.

    The question is not "does it fit?" but "does it beat what we already had?".
    Many macro series are near-random-walks that any smooth function tracks.

    `revision_state` records which vintage of the data the baselines saw. A
    random walk on final revised figures is a slightly unfair baseline for a
    forecasting claim -- the real-time forecaster only had the first
    published values -- so the state is recorded rather than assumed. Run the
    gauntlet on an `as_of` slice for the real-time version.
    """
    observed = _score(tree, panel, target, variables, coefficients)
    y = panel[target].to_numpy(dtype=float)

    baselines: dict[str, float] = {"mean": 0.0}
    # A within-entity lag, i.e. a random walk.
    lagged = panel.groupby(level="entity")[target].shift(1).to_numpy(dtype=float)
    mask = np.isfinite(lagged) & np.isfinite(y)
    if mask.sum() > 10:
        baselines["random_walk"] = r_squared(lagged[mask], y[mask])
    # Best single variable, linear.
    for v in variables:
        if v not in panel:
            continue
        x = panel[v].to_numpy(dtype=float)
        m = np.isfinite(x) & np.isfinite(y)
        if m.sum() > 10 and np.std(x[m]) > 0:
            fitted_line, _ = fit_affine(x[m], y[m])
            baselines[f"linear_{v}"] = r_squared(fitted_line, y[m])

    best_name = max(baselines, key=lambda k: baselines[k])
    best = baselines[best_name]
    # "Beats the baseline" requires a margin, learned the honest way: the
    # first exploratory sweep promoted candidates at R2=0.9991 against a
    # baseline of 0.9990 -- a fourth-decimal edge on a near-unit-root series,
    # not a finding. Two margins, both required:
    #
    # * RELATIVE: the candidate must explain at least `min_gain` of the
    #   variance the best baseline leaves unexplained. Scale-free, so a gain
    #   from 0.25 to 0.29 (5.4% of the remainder) and one from 0.90 to 0.95
    #   (50%) are judged on the same footing.
    # * ABSOLUTE: the gain must also be at least `min_abs_gain` in raw R2,
    #   which is what stops "15% of a residual of 0.001" from counting.
    absolute_gain = observed - best
    remaining = 1.0 - best
    relative_gain = absolute_gain / remaining if remaining > 1e-9 else 0.0
    passed = relative_gain >= min_gain and absolute_gain >= min_abs_gain
    outcome = Outcome.PASSED if passed else Outcome.FAILED
    return TestResult(
        "benchmark", outcome, observed, best,
        f"R2={observed:.3f} vs best baseline {best_name}={best:.3f} "
        f"(gain {absolute_gain:+.4f}, {relative_gain:.0%} of what it left "
        f"unexplained)",
        {
            "baselines": baselines,
            "revision_state": revision_state,
            "absolute_gain": absolute_gain,
            "relative_gain": relative_gain,
            "min_gain": min_gain,
            "min_abs_gain": min_abs_gain,
        },
    )


def bootstrap_stability(
    tree: Node, panel: pd.DataFrame, target: str, variables: Sequence[str],
    *, n: int = 50, seed: int = 0, threshold: float = 0.0,
) -> TestResult:
    """Resample entities and re-score the recovered form.

    Note the limitation, stated rather than hidden: this tests whether the
    *fitted form* holds up under resampling. The stronger test -- re-running
    discovery on each resample to see whether the same form is recovered at
    all -- is what `validation.md` specifies and is not yet implemented.
    """
    entities = sorted(set(panel.index.get_level_values("entity")))
    if len(entities) < 10:
        return TestResult("bootstrap", Outcome.INCONCLUSIVE, None, None,
                          f"only {len(entities)} entities to resample")
    rng = np.random.default_rng(seed)
    entity_level = panel.index.get_level_values("entity")
    scores = []
    for _ in range(n):
        drawn = rng.choice(entities, size=len(entities), replace=True)
        frame = panel[entity_level.isin(set(drawn))]
        if frame.empty:
            continue
        # Coefficients are refit on each resample, so the statistic measures
        # the stability of both the fit and the coefficients under resampling
        # rather than how one full-sample fit degrades on subsets.
        try:
            raw = _raw_predict(tree, frame, variables)
        except (KeyError, ValueError):
            continue
        refit, _ = fit_affine(raw, frame[target].to_numpy(dtype=float))
        s = r_squared(refit, frame[target].to_numpy(dtype=float))
        if np.isfinite(s):
            scores.append(s)
    if len(scores) < 10:
        return TestResult("bootstrap", Outcome.INCONCLUSIVE, None, None,
                          "too few resamples could be scored")
    arr = np.array(scores)
    low = float(np.quantile(arr, 0.05))
    outcome = Outcome.PASSED if low > threshold else Outcome.FAILED
    return TestResult(
        "bootstrap", outcome, low, threshold,
        f"5th-percentile R2={low:.3f} over {len(scores)} entity resamples",
        {"median": float(np.median(arr)), "n": len(scores),
         "limitation": "refits coefficients per resample; does not re-run discovery"},
    )


def alternative_source(
    tree: Node, panel: pd.DataFrame, target: str, variables: Sequence[str],
    *, swaps: dict[str, str], threshold: float = 0.05,
) -> TestResult:
    """Swap each variable for an independent measurement of the same concept.

    A relationship between GDP and energy use should survive measuring GDP the
    Penn World Table's way instead of the World Bank's. One that does not is
    telling you about a data-collection pipeline, not about economies -- the
    classic measurement artefact.

    `swaps` maps a variable (or the target) to a column in `panel` holding the
    alternative measurement, usually built from the concept registry
    (`registry.concepts.alternatives_for`). Each swap refits the affine
    coefficients -- the alternative is on its own scale by construction -- and
    the fit must hold up under EVERY available swap: agreeing with one
    alternative does not excuse collapsing under another.
    """
    applicable = {
        v: alt for v, alt in swaps.items()
        if v in (target, *variables) and alt in panel.columns
    }
    if not applicable:
        return TestResult(
            "alternative_source", Outcome.INCONCLUSIVE, None, None,
            "no alternative measurement available for any variable",
        )

    core = panel[[target, *variables]].replace([np.inf, -np.inf], np.nan).dropna()
    try:
        raw = _raw_predict(tree, core, variables)
    except (KeyError, ValueError):
        return TestResult("alternative_source", Outcome.INCONCLUSIVE, None, None,
                          "candidate could not be evaluated")
    fitted, _ = fit_affine(raw, core[target].to_numpy(dtype=float))
    observed = r_squared(fitted, core[target].to_numpy(dtype=float))
    if not np.isfinite(observed):
        return TestResult("alternative_source", Outcome.INCONCLUSIVE, None, None,
                          "candidate could not be scored on the original data")

    scores: dict[str, float] = {}
    for v, alt in applicable.items():
        sub = panel[[target, *variables, alt]].copy()
        sub[v] = sub[alt]
        sub = (
            sub[[target, *variables]]
            .replace([np.inf, -np.inf], np.nan)
            .dropna()
        )
        if len(sub) < 30:
            scores[f"{v}->{alt}"] = float("nan")
            continue
        try:
            swapped_raw = _raw_predict(tree, sub, variables)
        except (KeyError, ValueError):
            scores[f"{v}->{alt}"] = float("nan")
            continue
        y = sub[target].to_numpy(dtype=float)
        refit, _ = fit_affine(swapped_raw, y)
        scores[f"{v}->{alt}"] = r_squared(refit, y)

    finite = [s for s in scores.values() if np.isfinite(s)]
    if not finite:
        return TestResult(
            "alternative_source", Outcome.INCONCLUSIVE, None, None,
            "no swap had enough overlapping data to score",
            {"per_swap": scores},
        )
    worst = min(finite)
    # The bar is relative as well as absolute: a fit that halves when the
    # measurement changes has lost its claim to be about the concept, even if
    # what remains is technically positive.
    bar = max(threshold, 0.5 * observed)
    outcome = Outcome.PASSED if worst > bar else Outcome.FAILED
    return TestResult(
        "alternative_source", outcome, worst, bar,
        f"worst swapped R2={worst:.3f} vs bar {bar:.3f} "
        f"(original {observed:.3f}, {len(finite)} swaps)",
        {
            "per_swap": scores,
            "original": observed,
            "note": "affine coefficients refit per swap; nonlinear forms are "
            "scale-sensitive, so a pure unit conversion can shift the fit "
            "slightly even when the measurements agree",
        },
    )


# --- the gauntlet -----------------------------------------------------


def run_gauntlet(
    candidate: CandidateRelationship,
    data: GraphSlice,
    *,
    seed: int = 0,
    permutations: int = 200,
    alternatives: dict[str, str] | None = None,
    code_version: str = "0.1.0",
) -> ValidationRecord:
    """Subject a candidate to every applicable test.

    `alternatives` maps variables (or the target) to panel columns holding an
    independent measurement of the same concept; build it from
    `registry.concepts.alternatives_for` and include those columns in the
    slice. Without it, the alternative-source test is recorded as skipped.
    """
    started = time.monotonic()
    record = ValidationRecord(
        candidate=candidate,
        dataset_version=data.dataset_version,
        code_version=code_version,
        seed=seed,
    )

    form = next((e for e in candidate.evidence if e.kind == "functional_form"), None)
    if form is None:
        record.results["applicability"] = TestResult(
            "applicability", Outcome.SKIPPED, None, None,
            "no functional-form evidence; the gauntlet's tests are written for "
            "relationship candidates",
        )
        return record

    tree = Node.from_dict(form.detail["tree"])  # type: ignore[arg-type]
    coeffs = tuple(form.detail.get("coefficients", (1.0, 0.0)))  # type: ignore[arg-type]
    variables = sorted(tree.variables())
    target = str(candidate.subject[0])

    # Reconstruct EXACTLY the frame discovery fitted: same per-variable
    # transforms, same lag columns. Scoring a candidate fitted on growth
    # rates against a panel of levels is a silent false refutation -- the
    # evidence records the recipe, so the gauntlet replays it.
    from ..modules.symbolic.engine import apply_transform, base_name, build_frame

    transform = Transform(str(form.detail.get("transform", "levels")))
    variable_transforms = {
        k: Transform(str(v))
        for k, v in dict(form.detail.get("variable_transforms", {})).items()  # type: ignore[call-overload]
    }
    lags = {
        k: tuple(int(x) for x in v)
        for k, v in dict(form.detail.get("lags", {})).items()  # type: ignore[call-overload]
    }
    bases = sorted({base_name(v) for v in variables} | {target})

    missing = [b for b in bases if b not in data.panel.columns]
    if missing:
        record.results["applicability"] = TestResult(
            "applicability", Outcome.INCONCLUSIVE, None, None,
            f"slice lacks {missing}",
        )
        return record

    panel = build_frame(
        data.panel, target, [b for b in bases if b != target],
        transform, variable_transforms, lags,
    )
    # Alternative-measurement columns ride along, transformed the same way as
    # the variable they will substitute for.
    for v, alt in (alternatives or {}).items():
        if alt in data.panel.columns and alt not in panel.columns:
            alt_transform = variable_transforms.get(base_name(v), transform)
            panel[alt] = apply_transform(data.panel[[alt]], alt_transform)[alt]

    usable = panel[[target, *variables]].replace([np.inf, -np.inf], np.nan).dropna()

    record.results["permutation"] = permutation(
        tree, usable, target, variables, n=permutations, seed=seed,
        searched=max(1, candidate.searched_alternatives),
    )
    record.results["out_of_country"] = out_of_country(
        tree, usable, target, variables, seed=seed
    )
    record.results["out_of_time"] = out_of_time(
        tree, usable, target, variables, coefficients=coeffs
    )
    record.results["benchmark"] = benchmark(
        tree, usable, target, variables, coefficients=coeffs,
        revision_state=(
            f"as-published-by-{data.as_of}" if getattr(data, "as_of", None)
            else "latest-revision"
        ),
    )
    record.results["bootstrap"] = bootstrap_stability(
        tree, usable, target, variables, seed=seed
    )

    if alternatives:
        # The swap columns live in the full panel, not in `usable`, which was
        # narrowed to the candidate's own variables.
        record.results["alternative_source"] = alternative_source(
            tree, panel, target, variables, swaps=alternatives
        )
    else:
        record.results["alternative_source"] = TestResult(
            "alternative_source", Outcome.SKIPPED, None, None,
            "no alternative measurements supplied; build them from the "
            "concept registry and include the columns in the slice",
        )

    # Tests specified but not yet implemented are recorded as skipped rather
    # than omitted: an absent test must never read as a passed one.
    record.results["expert_review"] = TestResult(
        "expert_review", Outcome.SKIPPED, None, None,
        "requires a researcher; recorded here, not computed",
    )

    record.seconds = time.monotonic() - started
    return record


def promote(
    candidate: CandidateRelationship,
    record: ValidationRecord,
    refutation_condition: str,
) -> Hypothesis | None:
    """Turn a validated candidate into a hypothesis, or refuse.

    Returns None when a fatal test failed. The gauntlet is not advisory.
    """
    if record.fatal_failure:
        return None
    return Hypothesis(
        statement=candidate.statement,
        supporting=candidate.evidence,
        validation=record,
        refutation_condition=refutation_condition,
        scope=candidate.scope,
        searched_alternatives=candidate.searched_alternatives,
    )


def refutation_for(evidence: Evidence) -> str:
    """A concrete refutation condition derived from the evidence.

    Every hypothesis must state what would kill it, so this produces something
    specific and testable rather than a formula.
    """
    d = evidence.detail
    scope = evidence.scope
    return (
        f"This relationship is refuted if {d.get('expression')} fails to hold "
        f"(R2 <= 0) on countries outside {scope.describe()}, on data after "
        f"{scope.year_max}, or if its fit is not distinguishable from a "
        f"permutation null once the {d.get('searched_alternatives', 0):,} "
        f"candidate expressions searched are accounted for."
    )
