"""Validating curation proposals against the data.

The promotion gate. A proposal is metadata someone or something inferred; this
checks it against the values actually stored before it counts as trustworthy.

The principle is the one the EDA pass established: **detect by contradiction
between the claimed metadata and the observed values, never by guessing a
correction.** A silent rescale would fabricate a number wearing a plausible
unit, which is worse than leaving the indicator out.

A proposal that fails stays PROPOSED with the specific failure recorded. That
record is what makes hand curation tractable -- a curator sees which check
failed rather than facing 28,000 undifferentiated entries.

See `docs/specs/master-schema.md` section 3.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from ..types import CurationRecord, CurationTier, Indicator, Stationarity
from .indicators import IndicatorRegistry

# A share of a whole cannot legitimately exceed ~100. Enrolment ratios and a
# few debt-to-reserve measures can, so thresholds below are loose: the target
# is metadata wrong by a factor of 100, not values that are merely large.
_BOUNDED_SHARE = re.compile(
    r"% of (population|total|females|males|land|people|urban|rural|labor)"
    r"|access to|prevalence of|literacy rate|illiteracy",
    re.I,
)
# Unbounded by nature. Zimbabwe's 2008 money growth really was 7.8e10 percent,
# and a check that "corrected" it would destroy a true observation.
_UNBOUNDED_RATE = re.compile(
    r"growth|annual %|inflation|deflator|turnover|% change|interest rate|exchange rate",
    re.I,
)

NON_NEGATIVE_DIMENSIONS = {"count", "count/person", "mass", "energy", "area", "time"}

# A net flow may legitimately be negative even where the underlying stock
# cannot: Ethiopia's land-use-change emissions are negative because its forests
# absorbed more CO2 than the country emitted. A check that flagged those would
# be reporting a real measurement as an error.
_NET_FLOW = re.compile(
    r"\bnet\b|land[- ]use|including land|\bbalance\b|change in|\bsink\b",
    re.I,
)


@dataclass(frozen=True, slots=True)
class CheckOutcome:
    name: str
    passed: bool
    detail: str = ""


def check_unit_declared(indicator: Indicator, values: pd.Series) -> CheckOutcome:
    """VALIDATED requires a unit to have been validated.

    Every other check returns an early pass when there is no unit to check
    against, which opens a hole: demotion for a unit problem strips the unit,
    the next validation pass finds nothing left to contradict, and the
    indicator is quietly re-promoted carrying exactly the flaw it was demoted
    for. This check makes "no unit" a finding rather than a free pass -- an
    indicator without one stays PROPOSED until a curator supplies the unit.
    """
    if indicator.unit is None:
        return CheckOutcome(
            "unit_declared", False,
            "no unit declared; the distribution checks have nothing to "
            "contradict, so passing them is vacuous",
        )
    return CheckOutcome("unit_declared", True, str(indicator.unit))


def check_range_plausible(indicator: Indicator, values: pd.Series) -> CheckOutcome:
    """A bounded share whose median implies the wrong scale.

    The median, not the maximum, is what separates a mis-scaled series from a
    correct one with a fat tail: land shares legitimately exceed 100 for small
    territories while sitting at a median of 44, whereas a water-access series
    with a median of 3,200 is stored in basis points.
    """
    if indicator.unit is None or not indicator.unit.dimension.startswith("ratio"):
        return CheckOutcome("range_plausible", True, "not a ratio")
    label = indicator.label
    if _UNBOUNDED_RATE.search(label):
        return CheckOutcome("range_plausible", True, "unbounded by nature")
    if not _BOUNDED_SHARE.search(label):
        return CheckOutcome("range_plausible", True, "not a bounded share")
    median = float(values.median())
    if median > 200:
        return CheckOutcome(
            "range_plausible", False,
            f"label describes a share of a whole but the median is {median:,.0f}; "
            f"the stored unit is wrong, not the tail",
        )
    return CheckOutcome("range_plausible", True, f"median {median:,.2f}")


def check_sign(indicator: Indicator, values: pd.Series) -> CheckOutcome:
    """Quantities that cannot be negative."""
    if indicator.unit is None:
        return CheckOutcome("sign", True, "no unit claimed")
    if indicator.unit.dimension not in NON_NEGATIVE_DIMENSIONS:
        return CheckOutcome("sign", True, f"{indicator.unit.dimension} may be negative")
    if _NET_FLOW.search(indicator.label):
        return CheckOutcome(
            "sign", True, "net flow; may be negative (a sink, a deficit, a decline)"
        )
    n = int((values < 0).sum())
    if n:
        return CheckOutcome(
            "sign", False,
            f"{n:,} negative values for a {indicator.unit.dimension} quantity",
        )
    return CheckOutcome("sign", True, "no negative values")


def check_variation(indicator: Indicator, values: pd.Series) -> CheckOutcome:
    """A series with no variation carries no information.

    It will still correlate happily with anything else that is constant, and
    it survives most fit statistics, so it must not reach a search.
    """
    if values.nunique() <= 1:
        return CheckOutcome("variation", False, "every stored value is identical")
    return CheckOutcome("variation", True, f"{values.nunique():,} distinct values")


def check_coverage(indicator: Indicator, values: pd.Series, entities: int) -> CheckOutcome:
    """Too little data to support inference.

    Single-entity coverage is not automatically a defect. A FRED series is
    US-only by construction and deep in time; treating that as thin coverage
    would flag 44 legitimate series and point a curator at the wrong problem.
    What matters is whether there are enough *observations* to fit anything --
    for a one-country series that means a long time span.
    """
    if entities == 1:
        if len(values) < 40:
            return CheckOutcome(
                "coverage", False,
                f"single entity with only {len(values)} observations",
            )
        return CheckOutcome(
            "coverage", True,
            f"single-entity series, {len(values):,} observations "
            f"(time-series use only; not a cross-country variable)",
        )
    if entities < 5:
        return CheckOutcome(
            "coverage", False,
            f"covers only {entities} entities; any result would describe those "
            f"entities, not economies",
        )
    if len(values) < 30:
        return CheckOutcome("coverage", False, f"only {len(values)} observations")
    return CheckOutcome("coverage", True, f"{len(values):,} obs over {entities} entities")


def check_finite(indicator: Indicator, values: pd.Series) -> CheckOutcome:
    """Values that will break a fit."""
    bad = int((~np.isfinite(values)).sum())
    if bad:
        return CheckOutcome("finite", False, f"{bad:,} non-finite values stored")
    return CheckOutcome("finite", True, "all finite")


CHECKS = (
    check_unit_declared, check_range_plausible, check_sign,
    check_variation, check_finite,
)

# Checks whose failure impugns the UNIT. Only these trigger the unit strip:
# a wrong stationarity prior says nothing about whether "% of GDP" is true.
UNIT_CHECKS = frozenset({"unit_declared", "range_plausible", "sign"})


def check_stationarity_consistent(
    indicator: Indicator, frame: pd.DataFrame
) -> CheckOutcome:
    """A stationarity prior contradicted by the series' own trend.

    Found the honest way: the growth-mode sweep transformed each variable by
    its prior, and adult mortality -- labelled TYPICALLY_STATIONARY because
    the label heuristic read "rate" -- sailed through untransformed while
    trending downward for two decades in nearly every country. A wrong prior
    does not corrupt values, but it misdirects every transform decision made
    from metadata.

    The trend statistic is the median across entities of the Spearman rank
    correlation between value and year: robust to scale, and |rho| near 1
    means the series moves monotonically through the window in most
    countries. Thresholds are deliberately far apart (0.8 / 0.2) so only
    clear contradictions fail -- a prior in the ambiguous middle is a prior
    doing its imprecise job, not a wrong claim.
    """
    prior = indicator.stationarity_prior
    if prior not in {Stationarity.TYPICALLY_STATIONARY, Stationarity.TYPICALLY_TRENDING}:
        return CheckOutcome("stationarity", True, "no specific prior claimed")
    if not {"entity", "year", "value"} <= set(frame.columns):
        return CheckOutcome("stationarity", True, "no panel structure to test against")

    per_entity = []
    for _, grp in frame.groupby("entity"):
        if len(grp) < 10 or grp["value"].nunique() < 3:
            continue
        rho = grp["value"].corr(grp["year"], method="spearman")
        if pd.notna(rho):
            per_entity.append(abs(float(rho)))
    if len(per_entity) < 20:
        return CheckOutcome(
            "stationarity", True,
            f"only {len(per_entity)} entities with enough history to judge",
        )
    typical = float(pd.Series(per_entity).median())

    if prior is Stationarity.TYPICALLY_STATIONARY and typical >= 0.8:
        return CheckOutcome(
            "stationarity", False,
            f"labelled stationary but median |rank corr with year| is "
            f"{typical:.2f} across {len(per_entity)} entities: it trends",
        )
    if prior is Stationarity.TYPICALLY_TRENDING and typical <= 0.2:
        return CheckOutcome(
            "stationarity", False,
            f"labelled trending but median |rank corr with year| is "
            f"{typical:.2f} across {len(per_entity)} entities: it does not",
        )
    return CheckOutcome("stationarity", True, f"median |rank corr| {typical:.2f}")


@dataclass
class ValidationReport:
    validated: int = 0
    demoted: int = 0
    unchanged: int = 0
    no_data: int = 0
    failures: dict[str, int] | None = None

    def summary(self) -> str:
        fails = ", ".join(f"{k}={v}" for k, v in sorted((self.failures or {}).items()))
        return (
            f"{self.validated} validated, {self.demoted} demoted, "
            f"{self.unchanged} unchanged, {self.no_data} without data"
            + (f" | failures: {fails}" if fails else "")
        )


def validate_indicator(
    indicator: Indicator, values: pd.Series, entities: int,
    frame: pd.DataFrame | None = None,
) -> tuple[CurationTier, list[CheckOutcome]]:
    """Run every check and decide the tier.

    `frame` (entity/year/value) enables the panel-structure checks; without
    it they are skipped rather than guessed at.
    """
    outcomes = [c(indicator, values) for c in CHECKS]
    outcomes.append(check_coverage(indicator, values, entities))
    if frame is not None:
        outcomes.append(check_stationarity_consistent(indicator, frame))

    if indicator.curation is CurationTier.CURATED:
        # Hand curation is the ground truth the proposer is measured against,
        # so it is not demoted by an automated check -- but a failure is still
        # recorded, because it means either the data or the hand entry is wrong
        # and someone should look.
        return CurationTier.CURATED, outcomes

    # The stationarity check does not gate the tier: its remedy is removing
    # the contradicted prior (validate_registry does), and demotion would
    # evict an indicator whose values and units are fine over a label that
    # is merely advisory.
    gating = [o for o in outcomes if o.name != "stationarity"]
    return (
        CurationTier.VALIDATED if all(o.passed for o in gating) else CurationTier.PROPOSED
    ), outcomes


def validate_registry(
    registry: IndicatorRegistry, df: pd.DataFrame
) -> tuple[IndicatorRegistry, ValidationReport, dict[str, CurationRecord]]:
    """Check every stored indicator's metadata against its values.

    Indicators with no data stay as they are: absence of data is not evidence
    that the metadata is wrong, and demoting on it would punish breadth.
    """
    report = ValidationReport(failures={})
    records: dict[str, CurationRecord] = {}
    grouped = df.groupby("indicator")
    entity_counts = grouped["entity"].nunique()
    updated = IndicatorRegistry(list(registry))

    for indicator in registry:
        ident = str(indicator.id)
        if ident not in grouped.groups:
            report.no_data += 1
            continue

        group = grouped.get_group(ident)
        values = group["value"]
        tier, outcomes = validate_indicator(
            indicator, values, int(entity_counts[ident]), frame=group
        )
        failed = [o.name for o in outcomes if not o.passed]
        for name in failed:
            report.failures[name] = report.failures.get(name, 0) + 1  # type: ignore[union-attr]

        records[ident] = CurationRecord(
            tier=tier,
            method=(
                "hand" if indicator.curation is CurationTier.CURATED
                else "validated:distribution"
            ),
            checks_passed=tuple(o.name for o in outcomes if o.passed),
            checks_failed=tuple(failed),
            note="; ".join(o.detail for o in outcomes if not o.passed)[:400],
        )

        # Contradicted metadata is REMOVED, never flipped to the opposite
        # claim -- and only the metadata the failing check actually impugns.
        # A unit-check failure strips the unit: metadata known to contradict
        # its own data is worse than none, since it passes dimensional checks
        # it never earned. A stationarity contradiction resets the prior to
        # UNKNOWN and touches nothing else: a wrong prior says nothing about
        # whether "% of GDP" is true, and stripping the unit for it would
        # throw away validated metadata on an adjacent grievance.
        changes: dict[str, object] = {}
        if tier is not indicator.curation:
            changes["curation"] = tier
        if tier is CurationTier.PROPOSED and UNIT_CHECKS & set(failed):
            changes["unit"] = None
            changes["aggregation_rule"] = None
        if (
            "stationarity" in failed
            and indicator.curation is not CurationTier.CURATED
        ):
            changes["stationarity_prior"] = Stationarity.UNKNOWN
        if changes:
            updated.add(replace(indicator, **changes))  # type: ignore[arg-type]

        if tier is not indicator.curation:
            # Any downward move is a demotion, whether or not the indicator
            # was searchable before: "0 demoted" over a pass that moved 23
            # tiers down would be a false report.
            if tier is CurationTier.PROPOSED:
                report.demoted += 1
            elif tier is CurationTier.VALIDATED:
                report.validated += 1
        else:
            report.unchanged += 1

    return updated, report, records
