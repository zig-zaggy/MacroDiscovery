"""Figure: the accuracy/complexity Pareto front of a symbolic-regression search.

The core output of a search, and currently invisible in the terminal. The point
is not the best-fitting expression but the simplest one that fits well enough,
so the front -- not the winner -- is what a reader needs to see.

    python examples/figures/pareto_front.py [--mode dark] [--backend gplearn]

Edit this file to change this figure. Edit src/macrodiscovery/viz/theme.py to
change every figure.
"""

from __future__ import annotations

import argparse
import warnings

warnings.simplefilter("ignore")

import matplotlib.pyplot as plt

from macrodiscovery.graph.slice import build_slice
from macrodiscovery.graph.store import ObservationStore
from macrodiscovery.modules.base import RunContext
from macrodiscovery.modules.symbolic import EngineConfig, HypothesisEngine
from macrodiscovery.registry.indicators import IndicatorRegistry
from macrodiscovery.types import IndicatorId
from macrodiscovery.viz import footnote, label_point, save, theme, titles

# Chosen so the front has a shape. A target and candidates that share a
# dimension leave the search room to trade accuracy against complexity;
# CO2-per-capita against energy-per-capita does not, because the dimensional
# filter rejects every richer form and the "front" collapses to one point.
TARGET = "NY.GDP.PCAP.CD"
CANDIDATES = ["NY.GDP.MKTP.CD", "SP.POP.TOTL", "NE.EXP.GNFS.ZS", "NET.TRADE.EIGENVECTOR"]


def build(mode: str = "light", backend: str = "exhaustive"):  # type: ignore[no-untyped-def]
    th = theme(mode)
    th.apply()
    p = th.palette

    store = ObservationStore("data/store")
    registry = IndicatorRegistry.load("data/registry/indicators.json")
    sl = build_slice(store, registry, [TARGET, *CANDIDATES],
                     start=2015, end=2022, min_coverage=0.7)

    engine = HypothesisEngine(EngineConfig(
        target=IndicatorId(TARGET),
        candidates=tuple(IndicatorId(c) for c in CANDIDATES),
        backend=backend,
        # Room for the front to have a shape. At the default 12 the most
        # accurate form is truncated away and the "front" is a single point.
        max_complexity=16,
    ))
    result = engine.run(sl, RunContext(seed=0))
    if not result.evidence:
        raise SystemExit("no candidate survived the filters -- nothing to plot")

    points = sorted(
        ((e.detail["complexity"], e.detail["r2_in_sample"], e.detail["expression"])
         for e in result.evidence),
        key=lambda x: x[0],
    )
    complexity = [c for c, _, _ in points]
    fit = [f for _, f, _ in points]

    fig, ax = plt.subplots()

    # The front is a step function: at each complexity, the best fit achievable
    # at or below it. Drawing it as a connected line would imply intermediate
    # forms that were never found.
    ax.step(complexity, fit, where="post", color=p.accent,
            linewidth=th.layout.line_width, alpha=0.55, zorder=1)
    ax.scatter(complexity, fit, s=th.layout.marker_size + 20, color=p.accent,
               zorder=3, edgecolor=p.surface, linewidth=1.5)

    # Direct-label selectively: the simplest and the best-fitting, which are
    # the two a reader actually chooses between. The right-hand label is
    # anchored right-of-mark but drawn leftward, so a long expression cannot
    # run off the axis.
    for index in sorted({0, len(points) - 1}):
        c, f, expr = points[index]
        last = index == len(points) - 1
        label_point(
            ax, c, f, (f"{expr}  " if last else f"  {expr}"), theme=th,
            colour=p.text_primary, weight="600" if last else "normal",
            dx=-8 if last else 8, dy=14 if last else 0,
            ha="right" if last else "left",
        )

    ax.set_xlabel("Expression complexity (nodes)")
    ax.set_ylabel("In-sample R²  — screening only")
    ax.set_xlim(min(complexity) - 0.6, max(complexity) + 1.2)
    span = max(fit) - min(fit)
    ax.set_ylim(min(fit) - max(span * 0.4, 0.02), max(fit) + max(span * 1.1, 0.03))

    titles(
        ax,
        "Simplest adequate form, not the best-fitting one",
        f"{TARGET} vs {len(CANDIDATES)} candidates · {sl.n_entities} countries "
        f"{sl.scope.year_min}–{sl.scope.year_max} · {result.searched_alternatives:,} "
        f"expressions searched",
        theme=th,
    )
    footnote(
        fig,
        f"Backend: {backend}. In-sample fit is a screening statistic — none of these "
        f"has faced the validation gauntlet. Dataset {sl.dataset_version}.",
        theme=th,
    )
    return fig, th


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="light", choices=["light", "dark"])
    ap.add_argument("--backend", default="exhaustive")
    args = ap.parse_args()
    fig, _ = build(args.mode, args.backend)
    path = save(fig, "pareto-front", mode=args.mode)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
