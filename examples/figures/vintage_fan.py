"""Figure: the same quarter of GDP, published again and again.

The argument for vintage separation, drawn rather than asserted. Each line is
one quarter's estimate drifting across successive publications, as a percent
of its own first print. A model backtested on the final values saw numbers
that did not exist at the time.

    python examples/figures/vintage_fan.py [--mode dark]

Edit this file to change this figure. Edit src/macrodiscovery/viz/theme.py to
change every figure.
"""

from __future__ import annotations

import argparse
import warnings

warnings.simplefilter("ignore")

import matplotlib.pyplot as plt
import pandas as pd

from macrodiscovery.graph.store import ObservationStore
from macrodiscovery.viz import footnote, label_point, save, theme, titles

SERIES = "FRED.GDPC1"          # Real GDP, the canonical revised series
FIRST_RELEASE_FROM = 2015      # Keep the fan readable
HIGHLIGHTS = {(2020, 2): "Q2 2020", (2024, 1): "Q1 2024"}

# Only revisions within this window of the first print, and only up to the
# first comprehensive rebasing. A chained-dollar base change moves EVERY
# quarter's level together by ~9%, which is a units decision, not a
# re-measurement of that quarter's activity -- showing it as "revision" would
# overstate the case this figure is making. Genuine re-estimates move a level
# by well under 2% per step; a single-step jump beyond REBASE_STEP is a base
# change, and the path is truncated there.
WINDOW_YEARS = 1.6
REBASE_STEP = 2.0  # percent, single publication step


def build(mode: str = "light"):  # type: ignore[no-untyped-def]
    th = theme(mode)
    th.apply()
    p = th.palette

    store = ObservationStore("data/store")
    df = store.read([SERIES])
    df = df[df["frequency"] == "Q"].dropna(subset=["released_at"])
    df["released_at"] = pd.to_datetime(df["released_at"])

    fig, ax = plt.subplots()

    n_quarters = 0
    for (year, quarter), grp in df.groupby(["year", "subperiod"]):
        grp = grp.sort_values("released_at")
        if grp.empty or grp["released_at"].iloc[0].year < FIRST_RELEASE_FROM:
            continue
        first_value = grp["value"].iloc[0]
        first_date = grp["released_at"].iloc[0]
        years_since = (grp["released_at"] - first_date).dt.days / 365.25
        within = years_since <= WINDOW_YEARS
        grp, years_since = grp[within], years_since[within]
        deviation = (grp["value"] / first_value - 1.0) * 100
        steps = deviation.diff().abs()
        if (steps > REBASE_STEP).any():
            cut = steps[steps > REBASE_STEP].index[0]
            keep = deviation.index < cut
            grp, years_since, deviation = grp[keep], years_since[keep], deviation[keep]
        if len(grp) < 3:
            continue

        key = (int(year), int(quarter))
        if key in HIGHLIGHTS:
            colour = p.series[0] if quarter == 1 else p.series[1]
            ax.plot(years_since, deviation, color=colour,
                    linewidth=th.layout.line_width, zorder=3)
            ax.scatter(years_since, deviation, s=16, color=colour, zorder=4,
                       edgecolor=p.surface, linewidth=0.8)
            label_point(
                ax, float(years_since.iloc[-1]), float(deviation.iloc[-1]),
                f"  {HIGHLIGHTS[key]}", theme=th, colour=colour, weight="600",
            )
        else:
            # The fan: every other quarter, recessive. Its job is to show the
            # highlighted paths are typical, not cherry-picked.
            ax.plot(years_since, deviation, color=p.muted,
                    linewidth=0.8, alpha=0.55, zorder=1)
        n_quarters += 1

    ax.axhline(0, color=p.axis, linewidth=0.8, zorder=0)
    ax.set_xlabel("Years since first publication")
    ax.set_ylabel("Revision vs first estimate (%)")
    ax.set_xlim(left=-0.05)

    titles(
        ax,
        "A GDP figure is not a number; it is a sequence of numbers",
        f"US real GDP ({SERIES}): each line is ONE quarter's estimate across its "
        f"first {WINDOW_YEARS:g} years of publications · {n_quarters} quarters "
        f"since {FIRST_RELEASE_FROM}",
        theme=th,
    )
    footnote(
        fig,
        "Source: FRED/ALFRED real-time vintages. Q1 2024 was published five times, "
        "spanning 1.4% — enough to flip a marginal result.\n"
        "Comprehensive rebasings (which move all quarters' levels together) are "
        "truncated: they are a units decision, not a re-measurement.",
        theme=th,
    )
    return fig, th


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="light", choices=["light", "dark"])
    args = ap.parse_args()
    fig, _ = build(args.mode)
    print(f"wrote {save(fig, 'vintage-fan', mode=args.mode)}")


if __name__ == "__main__":
    main()
