"""Per-bloc fits: heterogeneity as a finding, not noise.

The gauntlet's out-of-country diagnosis says "conditional on something
country-specific; that condition may be the finding". This module chases that:
fit the same functional form separately inside each bloc -- income groups,
regions, or graph-defined memberships (euro area, OPEC, OECD) -- and report
where the coefficients diverge.

Two distinct readings, kept separate in the evidence:

* **Same form, different coefficients.** The relationship exists everywhere
  but its strength varies -- energy intensity of GDP differing between income
  groups is itself an economic fact.
* **Fit collapses in a bloc.** The relationship is conditional on something
  the bloc shares. That condition is a hypothesis the researcher did not
  have before.

A mean across blocs would hide exactly this; that is why the gauntlet's
out-of-country test reports per block and never averages, and this module is
the constructive counterpart.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from ...graph.relations import RelationStore
from ...registry.entities import EntityRegistry
from ...types import IndicatorId
from ..base import (
    Evidence,
    GraphSlice,
    RunContext,
    RunProvenance,
    Scope,
)
from .expression import Node, fit_affine, r_squared

VERSION = "0.1.0"


@dataclass(frozen=True, slots=True)
class BlocFit:
    """One bloc's refit of a shared functional form."""

    bloc: str
    n_entities: int
    n_rows: int
    r2: float
    slope: float
    intercept: float


def blocs_from_registry(
    entities: EntityRegistry, field: str = "income_group"
) -> dict[str, list[str]]:
    """Blocs from entity metadata: income groups or regions."""
    out: dict[str, list[str]] = {}
    for e in entities.countries():
        key = getattr(e, field, None)
        if key:
            out.setdefault(str(key), []).append(str(e.id))
    return out


def blocs_from_memberships(
    relations: RelationStore, orgs: list[str], year: int
) -> dict[str, list[str]]:
    """Blocs from MEMBER_OF relations: the graph defines the population.

    Membership is time-scoped, so the year matters: the euro area of 2001 and
    of 2015 are different populations, and using today's roster on old data
    would test a bloc that did not exist yet.
    """
    df = relations.read(["member_of"], start=year, end=year)
    if df.empty:
        return {}
    return {
        org: sorted(df[df["target"] == org]["source"].unique())
        for org in orgs
        if (df["target"] == org).any()
    }


def fit_per_bloc(
    tree: Node,
    panel,  # pd.DataFrame indexed (entity, year), containing target+variables
    target: str,
    blocs: dict[str, list[str]],
    *,
    min_rows: int = 30,
    min_entities: int = 5,
) -> list[BlocFit]:
    """Refit a form's affine coefficients inside each bloc.

    The FORM is held fixed -- the question is whether one relationship holds
    at different strengths, and letting each bloc pick its own form would
    change the question mid-answer. Blocs below the size floors are omitted
    rather than reported at meaningless precision.
    """
    variables = sorted(tree.variables())
    entity_level = panel.index.get_level_values("entity")
    out: list[BlocFit] = []
    for name, members in sorted(blocs.items()):
        frame = panel[entity_level.isin(set(members))]
        frame = frame[[target, *variables]].dropna()
        n_ent = int(frame.index.get_level_values("entity").nunique())
        if len(frame) < min_rows or n_ent < min_entities:
            continue
        env = {v: frame[v].to_numpy(dtype=float) for v in variables}
        try:
            raw = tree.evaluate(env)
        except (KeyError, ValueError):
            continue
        y = frame[target].to_numpy(dtype=float)
        fitted, (slope, intercept) = fit_affine(raw, y)
        out.append(BlocFit(
            bloc=name, n_entities=n_ent, n_rows=len(frame),
            r2=r_squared(fitted, y), slope=slope, intercept=intercept,
        ))
    return out


def heterogeneity_evidence(
    tree: Node,
    target: str,
    fits: list[BlocFit],
    data: GraphSlice,
    context: RunContext,
    *,
    bloc_kind: str,
    collapse_r2: float = 0.05,
) -> list[Evidence]:
    """Evidence about how the same form behaves across blocs."""
    if len(fits) < 2:
        return []
    slopes = [f.slope for f in fits if np.isfinite(f.slope)]
    r2s = {f.bloc: f.r2 for f in fits}
    held = [f for f in fits if f.r2 > collapse_r2]
    collapsed = [f for f in fits if f.r2 <= collapse_r2]

    detail = {
        "expression": str(tree),
        "target": target,
        "bloc_kind": bloc_kind,
        "fits": [asdict(f) for f in fits],
    }
    caveats = (
        *data.caveats(),
        "the form was selected on the pooled panel; per-bloc refits inherit "
        "that selection",
        "bloc coefficient differences are descriptive, not causal: blocs "
        "differ in many things besides membership",
    )
    prov = RunProvenance(
        module="symbolic_regression.blocs", module_version=VERSION,
        dataset_version=data.dataset_version, seed=context.seed,
    )
    scope = Scope(
        entities=data.scope.entities,
        year_min=data.scope.year_min, year_max=data.scope.year_max,
    )

    out: list[Evidence] = []
    if collapsed:
        names = ", ".join(f.bloc for f in collapsed)
        out.append(Evidence(
            kind="bloc_heterogeneity",
            claim=(
                f"{target} ~ {tree} holds in {len(held)} of {len(fits)} "
                f"{bloc_kind} blocs but collapses (R2<={collapse_r2}) in "
                f"{names}: the relationship is conditional on something "
                f"those blocs share"
            ),
            subject=(IndicatorId(target),),
            support=float(len(collapsed)) / len(fits),
            scope=scope, detail=detail, caveats=caveats, provenance=prov,
        ))
    elif slopes and min(slopes) != 0 and max(slopes) / min(slopes) > 2:
        hi = max(fits, key=lambda f: f.slope)
        lo = min(fits, key=lambda f: f.slope)
        out.append(Evidence(
            kind="bloc_heterogeneity",
            claim=(
                f"{target} ~ {tree} holds in every {bloc_kind} bloc but at "
                f"different strengths: slope {hi.slope:.3g} in {hi.bloc} vs "
                f"{lo.slope:.3g} in {lo.bloc}"
            ),
            subject=(IndicatorId(target),),
            support=0.5,
            scope=scope, detail=detail, caveats=caveats, provenance=prov,
        ))
    else:
        out.append(Evidence(
            kind="bloc_homogeneity",
            claim=(
                f"{target} ~ {tree} holds across all {len(fits)} {bloc_kind} "
                f"blocs with comparable coefficients: no bloc-level "
                f"conditionality detected"
            ),
            subject=(IndicatorId(target),),
            support=0.5,
            scope=scope, detail=detail, caveats=caveats, provenance=prov,
        ))
    return out
