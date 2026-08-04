"""Exploratory data analysis and data-quality profiling.

This is not analysis of the economy -- it is analysis of the *data*, and it runs
before any hypothesis engine touches it. The point is to find the ways this
dataset will mislead before something else does.

Every check here targets a specific failure mode that would otherwise surface
as a spurious "discovery": coverage that collapses under listwise deletion,
values that are physically impossible, series that are constant, indicators
that are near-duplicates of one another, and units that disagree within a
single indicator.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import pandas as pd

from .graph.store import ObservationStore
from .registry.indicators import IndicatorRegistry


@dataclass
class Finding:
    """One data-quality observation, with enough context to act on it."""

    kind: str
    severity: str  # "high" | "medium" | "low"
    subject: str
    detail: str
    count: int = 0

    def __str__(self) -> str:
        n = f" [{self.count:,}]" if self.count else ""
        return f"{self.severity.upper():6} {self.kind:22} {self.subject:34} {self.detail}{n}"


@dataclass
class Profile:
    """A summary of what is in the store and what is wrong with it."""

    observations: int
    indicators: int
    entities: int
    year_min: int
    year_max: int
    by_source: pd.Series
    by_frequency: pd.Series
    findings: list[Finding] = field(default_factory=list)

    def summary(self) -> str:
        return (
            f"{self.observations:,} observations | {self.indicators} indicators | "
            f"{self.entities} entities | {self.year_min}-{self.year_max}"
        )

    def by_severity(self, severity: str) -> list[Finding]:
        return [f for f in self.findings if f.severity == severity]


def load(store: ObservationStore, *, columns: list[str] | None = None) -> pd.DataFrame:
    """Load observations for analysis, dropping provenance text by default.

    The provenance columns are ~70% of the memory footprint and irrelevant to
    profiling, so they are excluded unless asked for.
    """
    df = store.read()
    if columns is None:
        columns = [
            "entity", "indicator", "year", "frequency", "value",
            "unit_dimension", "unit_currency", "unit_basis", "unit_scale",
            "flags", "released_at", "prov_source",
        ]
    return df[columns]


# --- individual checks -------------------------------------------------


def check_coverage(df: pd.DataFrame, *, thin_threshold: int = 5) -> list[Finding]:
    """Indicators or entities with too little data to support inference."""
    out: list[Finding] = []
    per_ind = df.groupby("indicator").size()
    thin = per_ind[per_ind < thin_threshold * 10]
    for ind, n in thin.items():
        out.append(
            Finding("thin-coverage", "medium", str(ind),
                    f"only {n} observations in total", int(n))
        )

    ent_per_ind = df.groupby("indicator")["entity"].nunique()
    narrow = ent_per_ind[ent_per_ind <= thin_threshold]
    for ind, n in narrow.items():
        out.append(
            Finding("few-entities", "medium", str(ind),
                    f"covers only {n} entities", int(n))
        )
    return out


def check_constant_series(df: pd.DataFrame) -> list[Finding]:
    """Entity-indicator series with no variation.

    A constant series carries no information but will happily correlate with
    anything else that is also constant, and it survives most fit statistics.
    """
    out: list[Finding] = []
    grouped = df.groupby(["indicator", "entity"])["value"]
    stats = grouped.agg(["nunique", "size"])
    constant = stats[(stats["nunique"] == 1) & (stats["size"] >= 5)]
    if constant.empty:
        return out
    by_ind = constant.groupby(level="indicator").size().sort_values(ascending=False)
    for ind, n in by_ind.head(20).items():
        out.append(
            Finding("constant-series", "medium", str(ind),
                    f"{n} entities have a single repeated value", int(n))
        )
    return out


def check_impossible_values(df: pd.DataFrame) -> list[Finding]:
    """Values outside what the unit permits.

    A percentage above 100 may be legitimate (gross enrolment ratios exceed
    100 by construction), so these are reported rather than rejected -- but a
    negative population or a share above 1,000% is a data error, and finding
    it here beats finding it in a result.
    """
    out: list[Finding] = []

    ratios = df[df["unit_dimension"] == "ratio"]
    if not ratios.empty:
        extreme = ratios[ratios["value"].abs() > 1000]
        if len(extreme):
            worst = extreme.groupby("indicator").size().sort_values(ascending=False)
            for ind, n in worst.head(10).items():
                mx = extreme[extreme["indicator"] == ind]["value"].abs().max()
                out.append(
                    Finding("extreme-ratio", "high", str(ind),
                            f"|value| up to {mx:,.0f} for a percentage", int(n))
                )

    counts = df[df["unit_dimension"].isin(["count", "count/person"])]
    negative = counts[counts["value"] < 0]
    if len(negative):
        for ind, n in negative.groupby("indicator").size().items():
            out.append(
                Finding("negative-count", "high", str(ind),
                        "count-dimensioned indicator has negative values", int(n))
            )

    for dim in ("mass", "energy", "area"):
        sub = df[df["unit_dimension"] == dim]
        neg = sub[sub["value"] < 0]
        if len(neg):
            for ind, n in neg.groupby("indicator").size().items():
                out.append(
                    Finding("negative-physical", "medium", str(ind),
                            f"{dim} indicator has negative values", int(n))
                )
    return out


# Labels that describe a share of a whole, which cannot legitimately exceed
# ~100%. Enrolment ratios and a few debt-to-reserve measures can exceed it, so
# the threshold below is deliberately loose -- the target is values off by a
# factor of 100, not values that are merely large.
_BOUNDED_SHARE = re.compile(
    r"% of (population|total|females|males|land|people|urban|rural|labor)"
    r"|access to|prevalence of|literacy rate|illiteracy",
    re.I,
)
# Growth, inflation and turnover are unbounded by nature: Zimbabwe's 2008 money
# growth really was 7.8e10 percent. These must never be flagged as scaling
# errors, or the check would "fix" real hyperinflation.
_UNBOUNDED_RATE = re.compile(
    r"growth|annual %|inflation|deflator|turnover|% change|interest rate|exchange rate",
    re.I,
)


def check_ratio_scaling(
    df: pd.DataFrame, registry: IndicatorRegistry, *, ceiling: float = 200.0
) -> list[Finding]:
    """Bounded shares whose values imply the wrong scale.

    Some World Bank archived series store basis points while their label says
    percent -- `SH.H2O.SAFE.ZS` reports Norway 1990 as 6600 for "% of
    population with access". The label is what auto-curation reads, so the unit
    ends up wrong by a factor of 100 and nothing downstream would notice.

    The data settles it: a share of a population that reads 6600 is not a
    share. Detection is by contradiction between label and values, never by
    guessing a correction factor, because a silent rescale would be a fabricated
    number wearing a plausible unit.
    """
    out: list[Finding] = []
    ratios = df[df["unit_dimension"] == "ratio"]
    if ratios.empty:
        return out

    # The median, not the maximum, is what separates a mis-scaled series from a
    # correct one with a fat tail. Land-share indicators legitimately exceed
    # 100 for small territories (23% of AG.LND.PPAS.ZS does) while sitting at a
    # median of 44 -- that series is fine. SH.H2O.SAFE.ZS has a median of 3,200,
    # which no share of a population can have. Judging on the maximum would
    # condemn both.
    stats = ratios.groupby("indicator")["value"].agg(
        ["median", "max", "size"]
    )
    for ind, row in stats.iterrows():
        entry = registry.get(str(ind))
        label = entry.label if entry else ""
        if _UNBOUNDED_RATE.search(label):
            continue  # Legitimately unbounded: growth, inflation, rates.
        if not _BOUNDED_SHARE.search(label):
            continue  # Not clearly a bounded share; needs a human, not a rule.
        if row["median"] <= ceiling:
            continue  # A fat tail, not a systematic mis-scaling.
        out.append(
            Finding(
                "ratio-scale-mismatch",
                "high",
                str(ind),
                f"label says share of a whole but the MEDIAN is "
                f"{row['median']:,.0f} "
                f"(max {row['max']:,.0f}); the stored unit is wrong, not the tail",
                int(row["size"]),
            )
        )
    return out


def check_unit_consistency(df: pd.DataFrame) -> list[Finding]:
    """Indicators whose observations disagree about their own units.

    A single indicator carrying two units means some values are off by a
    scale factor, and nothing downstream would notice.
    """
    out: list[Finding] = []
    units = df.groupby("indicator")[
        ["unit_dimension", "unit_currency", "unit_basis", "unit_scale"]
    ].nunique()
    mixed = units[(units > 1).any(axis=1)]
    for ind in mixed.index:
        sub = df[df["indicator"] == ind]
        combos = (
            sub[["unit_dimension", "unit_currency", "unit_basis", "unit_scale"]]
            .drop_duplicates()
            .to_dict("records")
        )
        out.append(
            Finding("mixed-units", "high", str(ind),
                    f"{len(combos)} different unit definitions: {combos[:3]}", len(combos))
        )
    return out


def check_duplicate_observations(df: pd.DataFrame) -> list[Finding]:
    """The same entity-period-indicator measured more than once.

    Legitimate when it is a revision (FRED vintages) or two sources disagreeing.
    A problem when it is one source repeating itself.
    """
    out: list[Finding] = []
    key = ["indicator", "entity", "year", "frequency", "prov_source"]
    dupes = df.duplicated(subset=key, keep=False)
    if not dupes.any():
        return out
    sub = df[dupes]
    by_source = sub.groupby("prov_source").size().sort_values(ascending=False)
    for src, n in by_source.items():
        # FRED vintages are expected: one period, many published revisions.
        severity = "low" if src == "fred" else "high"
        note = (
            "expected: ALFRED revision history"
            if src == "fred"
            else "same source reports one period more than once"
        )
        out.append(
            Finding("duplicate-observations", severity, str(src), note, int(n))
        )
    return out


def check_year_anomalies(df: pd.DataFrame, *, current_year: int = 2026) -> list[Finding]:
    """Periods that cannot be right."""
    out: list[Finding] = []
    future = df[df["year"] > current_year]
    if len(future):
        for ind, n in future.groupby("indicator").size().sort_values(ascending=False).head(10).items():
            out.append(
                Finding("future-period", "high", str(ind),
                        f"observations dated beyond {current_year}", int(n))
            )
    ancient = df[df["year"] < 1700]
    if len(ancient):
        out.append(
            Finding("implausible-year", "medium", "(various)",
                    "observations dated before 1700", int(len(ancient)))
        )
    return out


def check_missing_release_dates(df: pd.DataFrame) -> list[Finding]:
    """Observations that cannot enter a point-in-time query.

    Not an error, but it silently shrinks any as-of panel, so the size of the
    gap should be visible rather than discovered later.
    """
    out: list[Finding] = []
    missing = df["released_at"].isna()
    if not missing.any():
        return out
    by_source = df[missing].groupby("prov_source").size().sort_values(ascending=False)
    for src, n in by_source.items():
        share = n / len(df[df["prov_source"] == src])
        out.append(
            Finding("no-release-date", "medium" if share > 0.5 else "low", str(src),
                    f"{share:.0%} of this source lacks a release date "
                    f"and is excluded from as_of panels", int(n))
        )
    return out


def check_uncurated_in_store(
    df: pd.DataFrame, registry: IndicatorRegistry
) -> list[Finding]:
    """Stored indicators that are not curated, and so not searchable."""
    searchable = {str(i.id) for i in registry.searchable()}
    stored = set(df["indicator"].unique())
    uncurated = stored - searchable
    if not uncurated:
        return []
    return [
        Finding("uncurated-stored", "low", "(store)",
                f"{len(uncurated)} stored indicators are not curated and are "
                f"withheld from automated search", len(uncurated))
    ]


def profile(
    store: ObservationStore,
    registry: IndicatorRegistry | None = None,
    *,
    df: pd.DataFrame | None = None,
) -> Profile:
    """Run every check and return a full profile."""
    if df is None:
        df = load(store)

    p = Profile(
        observations=len(df),
        indicators=int(df["indicator"].nunique()),
        entities=int(df["entity"].nunique()),
        year_min=int(df["year"].min()),
        year_max=int(df["year"].max()),
        by_source=df["prov_source"].value_counts(),
        by_frequency=df["frequency"].value_counts(),
    )

    p.findings.extend(check_impossible_values(df))
    if registry is not None:
        p.findings.extend(check_ratio_scaling(df, registry))
    p.findings.extend(check_unit_consistency(df))
    p.findings.extend(check_duplicate_observations(df))
    p.findings.extend(check_year_anomalies(df))
    p.findings.extend(check_constant_series(df))
    p.findings.extend(check_missing_release_dates(df))
    p.findings.extend(check_coverage(df))
    if registry is not None:
        p.findings.extend(check_uncurated_in_store(df, registry))

    order = {"high": 0, "medium": 1, "low": 2}
    p.findings.sort(key=lambda f: (order[f.severity], -f.count))
    return p


# --- coverage analysis -------------------------------------------------


def coverage_matrix(df: pd.DataFrame, indicators: list[str]) -> pd.DataFrame:
    """Per-entity coverage for a set of indicators, as a fraction of years."""
    sub = df[df["indicator"].isin(indicators)]
    span = sub.groupby("indicator")["year"].agg(["min", "max"])
    years = (span["max"] - span["min"] + 1).to_dict()
    counts = sub.groupby(["entity", "indicator"]).size().unstack(fill_value=0)
    for ind in counts.columns:
        counts[ind] = counts[ind] / max(years.get(ind, 1), 1)
    return counts.clip(upper=1.0)


def survivor_curve(df: pd.DataFrame, indicators: list[str]) -> pd.DataFrame:
    """How many entities survive as indicators are added to a panel.

    This is the concrete form of the unbalanced-panel problem: it shows the
    point at which requiring one more variable costs most of the sample.
    """
    rows = []
    chosen: list[str] = []
    for ind in indicators:
        chosen.append(ind)
        sub = df[df["indicator"].isin(chosen)]
        per_entity = sub.groupby("entity")["indicator"].nunique()
        complete = int((per_entity == len(chosen)).sum())
        rows.append(
            {
                "n_indicators": len(chosen),
                "added": ind,
                "entities_with_all": complete,
            }
        )
    return pd.DataFrame(rows)
