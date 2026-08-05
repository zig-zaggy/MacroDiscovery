"""Figure: where the fitted form misses, and why that is the interesting part.

Predicted vs actual for the CO2 ~ sqrt(energy) candidate. The scatter's job
is not to celebrate the fit -- it is to show the residual STRUCTURE: the
countries far above the line burn carbon-heavy fuel mixes, the ones far
below run on hydro, geothermal and nuclear. The misses are where the next
variable is hiding, which is what a residual plot is for.

    python examples/figures/residual_scatter.py [--mode dark]

Edit this file to change this figure. Edit src/macrodiscovery/viz/theme.py to
change every figure.
"""

from __future__ import annotations

import argparse
import warnings

warnings.simplefilter("ignore")

import matplotlib.pyplot as plt
import numpy as np

from macrodiscovery.graph.slice import build_slice
from macrodiscovery.graph.store import ObservationStore
from macrodiscovery.modules.symbolic.expression import fit_affine, r_squared
from macrodiscovery.registry.indicators import IndicatorRegistry
from macrodiscovery.viz import footnote, label_point, save, theme, titles

TARGET = "EN.GHG.CO2.PC.CE.AR5"     # t CO2e per person
DRIVER = "EG.USE.PCAP.KG.OE"        # kg oil-equivalent per person
N_LABELLED = 7                      # Largest misses, by log-ratio


def build(mode: str = "light"):  # type: ignore[no-untyped-def]
    th = theme(mode)
    th.apply()
    p, t = th.palette, th.typography

    store = ObservationStore("data/store")
    registry = IndicatorRegistry.load("data/registry/indicators.json")
    sl = build_slice(store, registry, [TARGET, DRIVER],
                     start=2015, end=2022, min_coverage=0.5)
    panel = sl.panel.dropna()

    # Fit on the pooled panel, exactly as discovery does; display one year so
    # each country is one point rather than a smear of eight.
    raw = np.sqrt(panel[DRIVER].to_numpy(dtype=float))
    y = panel[TARGET].to_numpy(dtype=float)
    _, (slope, intercept) = fit_affine(raw, y)
    pooled_r2 = r_squared(slope * raw + intercept, y)

    years = panel.index.get_level_values("year")
    counts = panel.groupby(level="year").size()
    year = int(counts.idxmax())
    shown = panel[years == year].droplevel("year")
    predicted = slope * np.sqrt(shown[DRIVER].to_numpy(dtype=float)) + intercept
    actual = shown[TARGET].to_numpy(dtype=float)
    entities = list(shown.index)

    # Structure in the misses, measured in tonnes. A ratio measure would be
    # dominated by the low end, where the affine intercept drives predictions
    # toward zero and any ratio explodes -- an artefact of the form, not a
    # story about fuel mix.
    ok = (predicted > 0) & (actual > 0)
    miss = np.where(ok, actual - predicted, 0.0)
    worst = np.argsort(-np.abs(miss))[:N_LABELLED]

    fig, ax = plt.subplots(figsize=(th.layout.width, 5.2))
    lo = max(min(predicted[ok].min(), actual[ok].min()) * 0.7, 0.02)
    hi = max(predicted[ok].max(), actual[ok].max()) * 1.5
    ax.plot([lo, hi], [lo, hi], color=p.axis, linewidth=1.0, zorder=1)
    # Anchored low on the line, where the plot is sparse; the upper reach is
    # where the labelled outliers live.
    ax.text(lo * 6, lo * 6, "perfect prediction", rotation=45,
            rotation_mode="anchor", fontsize=t.annotation, color=p.text_muted,
            va="bottom", ha="center")

    ax.scatter(predicted[ok], actual[ok], s=th.layout.marker_size,
               color=p.accent, alpha=0.55, edgecolor=p.surface,
               linewidth=0.8, zorder=3)

    placed: list[tuple[float, float]] = []
    for i in worst:
        if not ok[i]:
            continue
        above = miss[i] > 0
        ax.scatter([predicted[i]], [actual[i]], s=th.layout.marker_size + 14,
                   color=p.series[1] if above else p.series[2],
                   edgecolor=p.surface, linewidth=1.2, zorder=4)
        # Two outliers can sit on top of each other (log axes compress);
        # when a label would land on an existing one, it flips to the left.
        flip = any(
            abs(np.log(predicted[i] / px)) < 0.15
            and abs(np.log(actual[i] / py)) < 0.15
            for px, py in placed
        )
        label_point(
            ax, float(predicted[i]), float(actual[i]),
            f"{entities[i]} " if flip else f" {entities[i]}",
            theme=th, colour=p.text_primary, weight="600",
            dx=-6 if flip else 6, dy=5 if above else -5,
            ha="right" if flip else "left",
        )
        placed.append((float(predicted[i]), float(actual[i])))

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel(f"Predicted CO2 per capita (t, from {slope:.4f}·√energy{intercept:+.2f})")
    ax.set_ylabel("Actual CO2 per capita (t)")

    titles(
        ax,
        "The residuals are the finding",
        f"CO2 ≈ sqrt(energy use) per capita, fitted 2015–2022 pooled "
        f"(R²={pooled_r2:.2f}), shown for {year} · above the line: "
        f"carbon-heavy fuel mix · below: hydro, nuclear, geothermal",
        theme=th,
    )
    footnote(
        fig,
        f"Sources: World Bank WDI ({TARGET}, {DRIVER}), {len(entities)} countries. "
        f"Both axes log. The form survived permutation, holdouts and both\n"
        f"measurement swaps but was refused promotion: it does not beat a "
        f"random walk. The residual structure is what a fuel-mix variable would explain.",
        theme=th,
    )
    return fig, th


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="light", choices=["light", "dark"])
    args = ap.parse_args()
    fig, _ = build(args.mode)
    print(f"wrote {save(fig, 'residual-scatter', mode=args.mode)}")


if __name__ == "__main__":
    main()
