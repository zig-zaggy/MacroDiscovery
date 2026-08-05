"""The hypothesis engine: symbolic regression as the first analytical module.

First because it directly serves the interpretability principle -- it returns
an equation a person can read, argue with, and test, rather than a fitted
weight vector. It holds no privileged position: its output is `Evidence` of
kind `functional_form`, weighted in synthesis alongside causal, network and
Bayesian evidence.

What it explicitly does NOT do: claim the discovered form is causal, or that
it is *the* relationship. It produces candidates for investigation.

See `docs/specs/hypothesis-engine.md`.
"""

from __future__ import annotations

import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from ...types import Indicator, IndicatorId
from ..base import (
    AnalyticalModule,
    DataRequirement,
    Direction,
    Evidence,
    GraphSlice,
    ModuleResult,
    RunContext,
    RunProvenance,
    Transform,
    register,
)
from .backends import Expression, SearchSpec, get_backend, pareto_front
from .expression import Dim, dim_of, identity_conflict, r_squared

VERSION = "0.1.0"


@dataclass(frozen=True, slots=True)
class EngineConfig:
    """How a search should be run. Every field ends up in the result."""

    target: IndicatorId
    candidates: tuple[IndicatorId, ...] = ()
    backend: str = "auto"
    transform: Transform = Transform.LEVELS
    max_complexity: int = 12
    max_candidates: int = 8
    min_observations: int = 40
    enforce_dimensions: bool = True
    enforce_identities: bool = True


def apply_transform(panel: pd.DataFrame, transform: Transform) -> pd.DataFrame:
    """Transform a panel before fitting.

    Most macro series trend, and two trending series correlate regardless of
    any relationship. Which transform was used is part of the claim, not an
    implementation detail -- a result on levels and the same result on growth
    rates are different statements.
    """
    if transform is Transform.LEVELS:
        return panel
    grouped = panel.groupby(level="entity")
    if transform is Transform.DIFFERENCE:
        return grouped.diff()
    if transform is Transform.LOG:
        return np.log(panel.where(panel > 0))
    if transform is Transform.LOG_DIFFERENCE:
        return np.log(panel.where(panel > 0)).groupby(level="entity").diff()
    if transform is Transform.WITHIN:
        # Removes exactly the cross-country variation some questions are about,
        # which is why it is a recorded choice rather than a default.
        return panel - grouped.transform("mean")
    return panel


class HypothesisEngine(AnalyticalModule):
    """Searches closed-form expressions relating indicators."""

    name = "symbolic_regression"
    version = VERSION
    evidence_kinds = frozenset({"functional_form"})

    def __init__(self, config: EngineConfig) -> None:
        self.config = config

    # -- contract --------------------------------------------------------

    def requirements(self, question: Any = None) -> DataRequirement:
        return DataRequirement(
            indicators=(self.config.target, *self.config.candidates),
            min_entities=10,
            min_periods=10,
            note="needs a target plus candidate variables, all curated",
        )

    def explain(self, evidence: Evidence) -> str:
        """Render evidence for a domain expert who has not read the code."""
        d = evidence.detail
        names: Mapping[str, str] = d.get("variable_labels", {})
        lines = [
            f"{evidence.claim}",
            "",
            f"Form:        {d.get('expression')}",
            "Variables:   " + ", ".join(f"{k} = {v}" for k, v in names.items()),
            f"Units:       {d.get('dimension', 'unknown')}",
            f"Transform:   {d.get('transform')}",
            f"Complexity:  {d.get('complexity')} nodes",
            f"In-sample R2: {d.get('r2_in_sample'):.4f}  "
            f"(SCREENING ONLY -- not evidence of validity)",
            f"Scope:       {evidence.scope.describe()}",
            f"Searched:    {d.get('searched_alternatives'):,} candidate expressions",
        ]
        if evidence.caveats:
            lines += ["", "Caveats:"] + [f"  - {c}" for c in evidence.caveats]
        lines += [
            "",
            "This is a candidate relationship, not a finding. It has not yet "
            "faced the validation gauntlet, and in-sample fit is a screening "
            "statistic only.",
        ]
        return "\n".join(lines)

    # -- execution -------------------------------------------------------

    def run(self, data: GraphSlice, context: RunContext) -> ModuleResult:
        started = time.monotonic()
        result = ModuleResult(module=self.name)
        cfg = self.config

        target = str(cfg.target)
        if target not in data.panel.columns:
            result.failed = f"target {target} is not in the slice"
            return result

        candidates = [str(c) for c in cfg.candidates] or [
            c for c in data.panel.columns if c != target
        ]
        candidates = [c for c in candidates if c in data.panel.columns and c != target]

        # Identity and circularity filtering, before any fitting. Excluding a
        # variable here is cheaper and safer than explaining afterwards why a
        # perfect fit was meaningless.
        excluded: dict[str, str] = {}
        if cfg.enforce_identities:
            lookup = lambda name: data.indicators.get(IndicatorId(name))  # noqa: E731
            for c in list(candidates):
                why = identity_conflict(cfg.target, {c}, lookup)
                if why:
                    excluded[c] = why
                    candidates.remove(c)
        if excluded:
            result.notes.append(
                f"excluded {len(excluded)} definitionally linked variables: "
                + "; ".join(f"{k} ({v})" for k, v in list(excluded.items())[:4])
            )
        if not candidates:
            result.failed = "no candidate variables survived identity filtering"
            return result

        if len(candidates) > cfg.max_candidates:
            # Truncation is part of the search's provenance: "best of what was
            # searched" is a different claim when 40 candidates were offered
            # and 8 were considered.
            result.notes.append(
                f"candidate list truncated from {len(candidates)} to "
                f"{cfg.max_candidates} (max_candidates); variables dropped: "
                f"{', '.join(candidates[cfg.max_candidates:])}"
            )
            candidates = candidates[: cfg.max_candidates]

        frame = apply_transform(data.panel[[target, *candidates]], cfg.transform)
        frame = frame.replace([np.inf, -np.inf], np.nan).dropna()
        if len(frame) < cfg.min_observations:
            result.failed = (
                f"only {len(frame)} complete observations after "
                f"{cfg.transform.value} transform (need {cfg.min_observations})"
            )
            return result

        X = {c: frame[c].to_numpy(dtype=float) for c in candidates}
        y = frame[target].to_numpy(dtype=float)

        dims: dict[str, Dim] = {}
        for c in candidates:
            dims[c] = dim_of(data.indicators.get(IndicatorId(c)))
        target_dim = dim_of(data.indicators.get(cfg.target))
        # A transformed panel is no longer in its original units: differences
        # keep them, logs and growth rates do not.
        if cfg.transform in {Transform.LOG, Transform.LOG_DIFFERENCE}:
            dims = {k: Dim() for k in dims}
            target_dim = Dim()

        spec = SearchSpec(
            max_complexity=cfg.max_complexity,
            dimensions=dims if cfg.enforce_dimensions else {},
            target_dimension=target_dim if cfg.enforce_dimensions else None,
            max_evaluations=context.max_evaluations,
        )

        backend = get_backend(cfg.backend)
        expressions, evaluated = backend.search(X, y, spec, context.seed)
        result.searched_alternatives = evaluated

        front = pareto_front(expressions)
        for expr in front:
            if expr.fit <= 0:
                continue
            result.evidence.append(
                self._to_evidence(
                    expr, data, frame, evaluated, backend.name, context.seed
                )
            )

        result.seconds = time.monotonic() - started
        if not result.evidence:
            result.notes.append(
                "no expression survived dimensional and identity filtering with "
                "positive explanatory power"
            )
        return result

    # -- evidence construction -------------------------------------------

    def _to_evidence(
        self,
        expr: Expression,
        data: GraphSlice,
        frame: pd.DataFrame,
        evaluated: int,
        backend: str,
        seed: int,
    ) -> Evidence:
        cfg = self.config
        used = sorted(expr.tree.variables())
        labels: dict[str, str] = {}
        for name in used:
            ind: Indicator | None = data.indicators.get(IndicatorId(name))
            labels[name] = ind.label if ind else name

        target_ind = data.indicators.get(cfg.target)
        target_label = target_ind.label if target_ind else str(cfg.target)

        direction = self._direction(expr, frame, used)
        caveats = list(data.caveats())
        caveats.append(
            "in-sample fit is a screening statistic; this candidate has not "
            "faced the validation gauntlet"
        )
        if cfg.transform is Transform.LEVELS:
            caveats.append(
                "fitted on levels without a cointegration check: trending series "
                "correlate regardless of any relationship"
            )
        if not cfg.enforce_dimensions:
            caveats.append("dimensional checking was disabled for this run")

        # support maps R^2 into [0,1] and stays module-internal by design: it
        # is comparable within symbolic regression and meaningless against a
        # causal test statistic.
        support = float(max(0.0, min(1.0, expr.fit)))

        return Evidence(
            kind="functional_form",
            claim=(
                f"{target_label} is approximated by {expr.tree} "
                f"(R2={expr.fit:.3f}, complexity {expr.complexity})"
            ),
            subject=(cfg.target, *(IndicatorId(u) for u in used)),
            support=support,
            direction=direction,
            scope=data.scope,
            detail={
                "expression": str(expr.tree),
                "tree": expr.tree.to_dict(),
                "coefficients": list(expr.coefficients),
                "complexity": expr.complexity,
                "r2_in_sample": expr.fit,
                "transform": cfg.transform.value,
                "variable_labels": labels,
                "dimension": str(dim_of(target_ind)),
                "searched_alternatives": evaluated,
                "n_observations": int(len(frame)),
                "backend": backend,
            },
            caveats=tuple(caveats),
            provenance=RunProvenance(
                module=self.name,
                module_version=self.version,
                dataset_version=data.dataset_version,
                seed=seed,
                backend=backend,
            ),
        )

    @staticmethod
    def _direction(expr: Expression, frame: pd.DataFrame, used: list[str]) -> Direction:
        """Sign of the relationship, where one variable makes that meaningful."""
        if len(used) != 1:
            return Direction.NONMONOTONIC
        x = frame[used[0]].to_numpy(dtype=float)
        env = {used[0]: x}
        try:
            pred = expr.tree.evaluate(env)
        except (KeyError, ValueError):
            return Direction.NONE
        mask = np.isfinite(pred) & np.isfinite(x)
        if mask.sum() < 3:
            return Direction.NONE
        corr = float(np.corrcoef(x[mask], pred[mask])[0, 1])
        if not np.isfinite(corr):
            return Direction.NONE
        return Direction.POSITIVE if corr > 0 else Direction.NEGATIVE


register(HypothesisEngine)


def screen_fit(pred: np.ndarray, actual: np.ndarray) -> float:
    """Re-exported so validation can score without importing a backend."""
    return r_squared(pred, actual)
