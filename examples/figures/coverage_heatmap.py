"""Figure: what fraction of the world each indicator actually covers, by year.

The single most important constraint on any cross-country result here is
coverage collapse -- requiring complete data on four ordinary indicators can
reduce 214 countries to one. This makes the collapse visible before it bites:
sparse early decades, sources that end (PWT stops in 2019), derived
indicators that exist only where their inputs do, and the recent-year cliff
where the latest figures have not landed yet.

    python examples/figures/coverage_heatmap.py [--mode dark]

Edit this file to change this figure. Edit src/macrodiscovery/viz/theme.py to
change every figure.
"""

from __future__ import annotations

import argparse
import warnings

warnings.simplefilter("ignore")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from macrodiscovery.graph.store import ObservationStore
from macrodiscovery.registry.entities import EntityRegistry
from macrodiscovery.viz import footnote, save, theme, titles

# Ordered top to bottom as plotted: a tour across layers, ending with the
# derived network indicators whose narrow span is part of the story.
INDICATORS = [
    ("SP.POP.TOTL", "Population"),
    ("SP.DYN.LE00.IN", "Life expectancy"),
    ("NY.GDP.MKTP.CD", "GDP (current US$)"),
    ("FP.CPI.TOTL.ZG", "Inflation"),
    ("NE.TRD.GNFS.ZS", "Trade openness"),
    ("SL.UEM.TOTL.ZS", "Unemployment"),
    ("GC.DOD.TOTL.GD.ZS", "Government debt"),
    ("EG.USE.PCAP.KG.OE", "Energy use pc"),
    ("EN.GHG.CO2.PC.CE.AR5", "CO2 pc"),
    ("OWID.CO2.TOTAL", "CO2 (OWID)"),
    ("PWT.RGDPE", "Real GDP (PWT)"),
    ("PWT.CTFP", "TFP (PWT)"),
    ("NET.TRADE.EIGENVECTOR", "Trade centrality*"),
    ("NET.TRADE.PARTNER_GROWTH", "Partner growth*"),
]
START, END = 1960, 2025


def build(mode: str = "light"):  # type: ignore[no-untyped-def]
    th = theme(mode)
    th.apply()
    p = th.palette

    store = ObservationStore("data/store")
    entities = EntityRegistry.load("data/registry/entities.json")
    countries = {e.id for e in entities.countries()}
    n_countries = len(countries)

    years = np.arange(START, END + 1)
    grid = np.full((len(INDICATORS), len(years)), np.nan)
    for row, (ident, _) in enumerate(INDICATORS):
        df = store.read([ident], start=START, end=END)
        if df.empty:
            continue
        df = df[(df["frequency"] == "A") & df["entity"].isin(countries)]
        counts = df.groupby("year")["entity"].nunique()
        for year, n in counts.items():
            grid[row, int(year) - START] = n / n_countries

    cmap = LinearSegmentedColormap.from_list("seq", list(p.sequential))
    cmap.set_bad(p.surface)

    fig, ax = plt.subplots(figsize=(th.layout.width, 4.6))
    mesh = ax.pcolormesh(
        np.arange(START, END + 2) - 0.5, np.arange(len(INDICATORS) + 1) - 0.5, grid,
        cmap=cmap, vmin=0.0, vmax=1.0,
        # A hairline of surface between cells, the fills-need-spacers rule.
        edgecolors=p.surface, linewidth=0.4,
    )
    ax.invert_yaxis()
    ax.set_yticks(range(len(INDICATORS)))
    ax.set_yticklabels([label for _, label in INDICATORS])
    ax.set_xlim(START - 0.5, END + 0.5)
    ax.grid(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)

    bar = fig.colorbar(mesh, ax=ax, fraction=0.035, pad=0.02)
    bar.set_label(f"Share of {n_countries} countries with data",
                  fontsize=th.typography.label, color=p.text_secondary)
    bar.ax.tick_params(labelsize=th.typography.tick, color=p.axis,
                       labelcolor=p.text_muted)
    bar.outline.set_visible(False)

    titles(
        ax,
        "Where the data actually is",
        "Yearly country coverage per indicator · blank = no observations "
        "stored for that year",
        theme=th,
    )
    footnote(
        fig,
        "Sources: World Bank WDI, OWID, Penn World Table, and derived network "
        "indicators (*computed from Comtrade trade edges, 2015-2022).\n"
        "Requiring complete data on several indicators at once multiplies these "
        "gaps: coverage collapse is checked per slice, not assumed away.",
        theme=th,
    )
    return fig, th


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="light", choices=["light", "dark"])
    args = ap.parse_args()
    fig, _ = build(args.mode)
    print(f"wrote {save(fig, 'coverage-heatmap', mode=args.mode)}")


if __name__ == "__main__":
    main()
