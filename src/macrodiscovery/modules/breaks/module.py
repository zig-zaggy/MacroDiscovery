"""Structural breaks: change-point detection as an analytical module.

The gauntlet's out-of-time diagnosis says "likely a structural break; ask the
time-series module" -- this is that module. It answers two questions:

* **Per country**: where does a series' mean shift? A relationship fitted
  across a break is fitted across two regimes wearing one label.
* **Across countries**: do breaks cluster in particular years? Synchronised
  breaks mark common shocks (2009, 2020) and are evidence about the world,
  not about any one country's data.

Method: PELT (Killick, Fearnhead & Eckley 2012) with an L2 cost on the
standardised series -- mean-shift detection, the reading a macro researcher
means by "break". Series are standardised first so one penalty works across
indicators with wildly different scales.

Honesty constraints, encoded rather than hoped for:

* A detected break is a *description of the series*, never an explanation.
  The 2009 break in trade is the crisis; the module cannot know that.
* Annual data cannot locate a break more precisely than the year.
* Short series have low power, and breaks within `min_size` of either end
  are undetectable by construction: an absent break is not evidence of
  stability.
* Only shifts of at least `min_shift_sigma` standard deviations are
  reported. Below that, "break" would dignify noise.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

from ...types import IndicatorId, Layer
from ..base import (
    AnalyticalModule,
    DataRequirement,
    Evidence,
    GraphSlice,
    ModuleResult,
    RunContext,
    RunProvenance,
    Scope,
    register,
)

VERSION = "0.1.0"


@dataclass(frozen=True, slots=True)
class BreaksConfig:
    indicators: tuple[IndicatorId, ...] = ()  # Default: every slice column
    min_years: int = 12       # Below this, detection is noise-reading
    min_size: int = 4         # Shortest regime PELT may propose
    penalty_scale: float = 3.0  # pen = scale * log(n) on standardised data
    min_shift_sigma: float = 0.8  # Smallest reportable mean shift
    sync_threshold: float = 0.2   # Fraction of entities breaking together


@dataclass(frozen=True, slots=True)
class EntityBreak:
    entity: str
    year: int
    shift_sigma: float  # Signed mean shift, in within-series standard deviations
    mean_before: float
    mean_after: float


class StructuralBreaks(AnalyticalModule):
    """Detects mean shifts per entity and synchronised shifts across them."""

    name = "structural_breaks"
    version = VERSION
    evidence_kinds = frozenset({"structural_break", "common_shock"})

    def __init__(self, config: BreaksConfig | None = None) -> None:
        self.config = config or BreaksConfig()

    # -- contract --------------------------------------------------------

    def requirements(self, question: Any = None) -> DataRequirement:
        return DataRequirement(
            indicators=self.config.indicators,
            min_entities=1,   # A single deep series is a valid subject
            min_periods=self.config.min_years,
            note="needs runs of consecutive annual observations per entity",
        )

    def explain(self, evidence: Evidence) -> str:
        d = evidence.detail
        lines = [evidence.claim, ""]
        if evidence.kind == "structural_break":
            lines.append(f"Indicator: {d.get('indicator')}")
            lines.append(f"Detected:  mean shifts in {d.get('n_with_breaks')} of "
                         f"{d.get('n_series')} country series")
            top = d.get("largest", [])
            if top:
                lines.append("Largest shifts:")
                for b in top[:5]:
                    lines.append(
                        f"  {b['entity']} {b['year']}: mean {b['mean_before']:,.3g} "
                        f"-> {b['mean_after']:,.3g} ({b['shift_sigma']:+.1f} sigma)"
                    )
        elif evidence.kind == "common_shock":
            lines.append(f"Indicator: {d.get('indicator')}")
            for year, frac in d.get("years", []):
                lines.append(f"  {year}: {frac:.0%} of countries shift together")
        if evidence.caveats:
            lines += ["", "Caveats:"] + [f"  - {c}" for c in evidence.caveats]
        lines += [
            "",
            "A break is a description of the series, not an explanation. "
            "What happened in that year is a question for a researcher.",
        ]
        return "\n".join(lines)

    # -- execution -------------------------------------------------------

    def run(self, data: GraphSlice, context: RunContext) -> ModuleResult:
        import ruptures as rpt

        started = time.monotonic()
        result = ModuleResult(module=self.name)
        cfg = self.config

        wanted = [str(i) for i in cfg.indicators] or list(data.panel.columns)
        wanted = [w for w in wanted if w in data.panel.columns]
        if not wanted:
            result.failed = "no requested indicator is in the slice"
            return result

        for indicator in wanted:
            series_by_entity = data.panel[indicator].dropna()
            breaks: list[EntityBreak] = []
            n_series = 0

            for entity, s in series_by_entity.groupby(level="entity"):
                s = s.droplevel("entity").sort_index()
                # Consecutive years only: PELT assumes evenly spaced samples,
                # and a gap spliced shut fabricates a jump at the seam.
                s = _longest_consecutive_run(s)
                if len(s) < cfg.min_years:
                    continue
                n_series += 1
                found = _detect(
                    s, min_size=cfg.min_size,
                    penalty_scale=cfg.penalty_scale,
                    min_shift_sigma=cfg.min_shift_sigma,
                    detector=rpt,
                )
                breaks.extend(
                    EntityBreak(str(entity), year, shift, before, after)
                    for year, shift, before, after in found
                )
                result.searched_alternatives += 1

            if n_series == 0:
                continue

            result.evidence.extend(
                self._series_evidence(indicator, breaks, n_series, data, context)
            )
            result.evidence.extend(
                self._synchrony_evidence(indicator, breaks, n_series, data, context)
            )

        result.seconds = time.monotonic() - started
        if not result.evidence:
            result.notes.append(
                "no series was long enough, or no shift cleared the "
                f"{cfg.min_shift_sigma}-sigma reporting floor"
            )
        return result

    # -- evidence --------------------------------------------------------

    def _series_evidence(
        self, indicator: str, breaks: list[EntityBreak], n_series: int,
        data: GraphSlice, context: RunContext,
    ) -> list[Evidence]:
        if not breaks:
            return []
        entities = tuple(sorted({b.entity for b in breaks}))
        largest = sorted(breaks, key=lambda b: -abs(b.shift_sigma))
        caveats = self._caveats(data)
        return [Evidence(
            kind="structural_break",
            claim=(
                f"{indicator} shows mean shifts of at least "
                f"{self.config.min_shift_sigma:.1f} sigma in {len(entities)} of "
                f"{n_series} country series"
            ),
            subject=(IndicatorId(indicator),),
            support=min(1.0, len(entities) / max(1, n_series)),
            scope=Scope(
                entities=tuple(entities),  # type: ignore[arg-type]
                year_min=data.scope.year_min, year_max=data.scope.year_max,
            ),
            detail={
                "indicator": indicator,
                "n_series": n_series,
                "n_with_breaks": len(entities),
                "breaks": [asdict(b) for b in breaks],
                "largest": [asdict(b) for b in largest[:10]],
            },
            caveats=caveats,
            provenance=self._prov(data, context),
        )]

    def _synchrony_evidence(
        self, indicator: str, breaks: list[EntityBreak], n_series: int,
        data: GraphSlice, context: RunContext,
    ) -> list[Evidence]:
        if not breaks or n_series < 10:
            return []
        counts: dict[int, int] = {}
        for b in breaks:
            counts[b.year] = counts.get(b.year, 0) + 1
        sync = sorted(
            ((year, n / n_series) for year, n in counts.items()
             if n / n_series >= self.config.sync_threshold),
            key=lambda kv: -kv[1],
        )
        if not sync:
            return []
        year_list = ", ".join(str(y) for y, _ in sync)
        return [Evidence(
            kind="common_shock",
            claim=(
                f"Breaks in {indicator} cluster in {year_list}: a synchronised "
                f"shift across countries, which marks a common shock rather "
                f"than country-level noise"
            ),
            subject=(IndicatorId(indicator),),
            support=float(min(1.0, sync[0][1])),
            scope=Scope(
                entities=tuple(sorted({b.entity for b in breaks})),  # type: ignore[arg-type]
                year_min=data.scope.year_min, year_max=data.scope.year_max,
            ),
            detail={
                "indicator": indicator,
                "years": [(int(y), float(f)) for y, f in sync],
                "n_series": n_series,
            },
            caveats=self._caveats(data),
            provenance=self._prov(data, context),
        )]

    def _caveats(self, data: GraphSlice) -> tuple[str, ...]:
        return (
            *data.caveats(),
            "a detected break describes the series; it does not identify a cause",
            "annual data cannot locate a break more precisely than the year",
            f"breaks within {self.config.min_size} years of either end of a "
            f"series are undetectable by construction",
        )

    def _prov(self, data: GraphSlice, context: RunContext) -> RunProvenance:
        return RunProvenance(
            module=self.name, module_version=self.version,
            dataset_version=data.dataset_version, seed=context.seed,
        )


def _longest_consecutive_run(s: pd.Series) -> pd.Series:
    """The longest stretch of consecutive years in an annual series."""
    if s.empty:
        return s
    years = s.index.to_numpy()
    gaps = np.flatnonzero(np.diff(years) != 1)
    starts = np.concatenate(([0], gaps + 1))
    ends = np.concatenate((gaps + 1, [len(years)]))
    lengths = ends - starts
    i = int(np.argmax(lengths))
    return s.iloc[starts[i]:ends[i]]


def _detect(
    s: pd.Series, *, min_size: int, penalty_scale: float,
    min_shift_sigma: float, detector: Any,
) -> list[tuple[int, float, float, float]]:
    """PELT mean-shift detection on one standardised series.

    Returns (first_year_of_new_regime, shift_in_sigma, mean_before,
    mean_after) per surviving break.
    """
    values = s.to_numpy(dtype=float)
    sigma = float(np.std(values))
    if sigma <= 0:
        return []
    z = (values - float(np.mean(values))) / sigma

    algo = detector.Pelt(model="l2", min_size=min_size, jump=1).fit(z.reshape(-1, 1))
    penalty = penalty_scale * np.log(len(z))
    ends = algo.predict(pen=penalty)  # Regime end indices; last is len(z)

    out: list[tuple[int, float, float, float]] = []
    boundaries = [0, *ends[:-1], len(z)]
    for i in range(1, len(boundaries) - 1):
        left = values[boundaries[i - 1]:boundaries[i]]
        right = values[boundaries[i]:boundaries[i + 1]]
        if not len(left) or not len(right):
            continue
        shift = (float(np.mean(right)) - float(np.mean(left))) / sigma
        if abs(shift) < min_shift_sigma:
            continue
        year = int(s.index[boundaries[i]])
        out.append((year, shift, float(np.mean(left)), float(np.mean(right))))
    return out


register(StructuralBreaks)
