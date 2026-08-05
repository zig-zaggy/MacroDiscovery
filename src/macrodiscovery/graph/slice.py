"""Building a `GraphSlice` from the store.

The boundary between storage and analysis. A module never reaches for the
store; it receives an immutable, self-describing extract that carries its own
indicator metadata, dataset version, and a record of what extraction dropped.

Only curated indicators are admitted by default. An indicator without a
verified dimension cannot be dimensionally checked, and admitting it would
disable the filter precisely where it is trusted (ADR-0006).
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date

import numpy as np

from ..modules.base import GraphSlice, Scope
from ..registry.indicators import IndicatorRegistry
from ..types import EntityId, IndicatorId
from .store import ObservationStore


class SliceError(ValueError):
    """A slice could not be built as requested."""


def build_slice(
    store: ObservationStore,
    registry: IndicatorRegistry,
    indicators: Sequence[str],
    *,
    entities: Sequence[str] | None = None,
    start: int | None = None,
    end: int | None = None,
    as_of: date | None = None,
    min_coverage: float = 0.0,
    curated_only: bool = True,
    frequency: str = "A",
) -> GraphSlice:
    """Extract a panel and everything a module needs to interpret it.

    `as_of` builds a point-in-time slice: only observations published by that
    date are admitted, which is what makes a forecasting claim honest. It
    fails closed -- observations without a release date are excluded, so
    sources that do not record vintages (most of WDI) thin out sharply. That
    is the correct behaviour: "we cannot show this was knowable" is not
    licence to assume it was.
    """
    wanted = [str(i) for i in indicators]

    if curated_only:
        searchable = {str(i.id) for i in registry.searchable()}
        rejected = [i for i in wanted if i not in searchable]
        wanted = [i for i in wanted if i in searchable]
        if rejected and not wanted:
            raise SliceError(
                f"none of the requested indicators are curated: {rejected[:5]}. "
                f"Uncurated indicators are withheld from automated search "
                f"because their units are unverified."
            )
    else:
        rejected = []

    if not wanted:
        raise SliceError("no indicators requested")

    df = store.read(wanted, entities=entities, start=start, end=end, as_of=as_of)
    if df.empty:
        raise SliceError(
            f"no observations for {wanted[:5]}"
            + (f" knowable by {as_of}" if as_of else "")
        )

    df = df[df["frequency"] == frequency]
    if df.empty:
        raise SliceError(f"no {frequency}-frequency observations for {wanted[:5]}")

    dropped: dict[str, int] = {}
    if rejected:
        dropped["uncurated_excluded"] = len(rejected)

    # A vintage source stores every revision. For analysis take the latest
    # published value per cell; point-in-time work uses as_of_panel instead.
    before = len(df)
    # na_position="first" so a row with no release date loses to any dated
    # revision: NaN sorts last by default, which would let an undated row
    # shadow a real vintage.
    df = df.sort_values("released_at", na_position="first").drop_duplicates(
        subset=["entity", "indicator", "year", "frequency"], keep="last"
    )
    if before != len(df):
        dropped["superseded_revisions"] = before - len(df)

    panel = df.pivot_table(
        index=["entity", "year"], columns="indicator", values="value", aggfunc="first"
    )
    for ind in wanted:
        if ind not in panel.columns:
            panel[ind] = np.nan
            dropped[f"absent_{ind}"] = 1
    panel = panel[wanted].sort_index()

    if min_coverage > 0:
        coverage = panel.notna().groupby(level="entity").mean().mean(axis=1)
        keep = coverage[coverage >= min_coverage].index
        n_before = panel.index.get_level_values("entity").nunique()
        panel = panel[panel.index.get_level_values("entity").isin(keep)]
        n_after = panel.index.get_level_values("entity").nunique()
        if n_after < n_before:
            # Recorded because listwise deletion across many indicators can
            # quietly reduce a 200-country panel to a handful of rich ones,
            # and any result from that panel is about those countries.
            dropped[f"below_coverage_{min_coverage}"] = n_before - n_after

    if panel.empty:
        raise SliceError("no rows survived extraction")

    meta = {IndicatorId(i): registry.get(i) for i in wanted}
    years = panel.index.get_level_values("year")
    ents = tuple(
        EntityId(e) for e in sorted(set(panel.index.get_level_values("entity")))
    )
    layers = frozenset(m.layer for m in meta.values() if m is not None)

    return GraphSlice(
        panel=panel,
        indicators={k: v for k, v in meta.items() if v is not None},
        dataset_version=store.dataset_version(),
        scope=Scope(
            entities=ents,
            year_min=int(years.min()),
            year_max=int(years.max()),
            layers=layers,
        ),
        dropped=dropped,
        as_of=as_of,
    )
