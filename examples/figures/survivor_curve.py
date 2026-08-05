"""Figure: attrition through the validation gauntlet.

Runs several real discovery searches, sends every Pareto-front candidate
through the gauntlet, and draws where they die. The point of the figure is
the shape of the attrition, and the point of the system is that there IS
attrition: a pipeline whose candidates all survive is not testing them.

Stages follow the gauntlet's fatality rules in order: a candidate that fails
permutation is noise; one that fails both holdouts describes its sample; one
that loses to a simple baseline has not earned attention. Survivors of all
three are promotable.

    python examples/figures/survivor_curve.py [--mode dark]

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
from macrodiscovery.modules.base import CandidateRelationship, RunContext
from macrodiscovery.modules.symbolic import EngineConfig, HypothesisEngine
from macrodiscovery.registry.indicators import IndicatorRegistry
from macrodiscovery.types import IndicatorId
from macrodiscovery.validation.gauntlet import Outcome, run_gauntlet
from macrodiscovery.viz import footnote, save, theme, titles

# Several searches across domains, so the funnel is not one story retold.
# The last one is the search that produced the project's first survivor.
SEARCHES: list[dict] = [
    {"target": "EN.GHG.CO2.PC.CE.AR5",
     "candidates": ["EG.USE.PCAP.KG.OE", "NY.GDP.PCAP.CD", "EG.FEC.RNEW.ZS"]},
    {"target": "NY.GDP.PCAP.CD",
     "candidates": ["NY.GDP.MKTP.CD", "SP.POP.TOTL", "NE.EXP.GNFS.ZS",
                    "NET.TRADE.EIGENVECTOR"]},
    {"target": "SP.DYN.LE00.IN",
     "candidates": ["NY.GDP.PCAP.CD", "EG.USE.PCAP.KG.OE", "SP.URB.TOTL.IN.ZS"]},
    {"target": "FP.CPI.TOTL.ZG",
     "candidates": ["NY.GDP.MKTP.KD.ZG", "PA.NUS.FCRF", "SL.UEM.TOTL.ZS"]},
    {"target": "NE.TRD.GNFS.ZS",
     "candidates": ["PA.NUS.FCRF", "NY.GDP.MKTP.CD", "SP.POP.TOTL"]},
    {"target": "NY.GDP.MKTP.KD.ZG",
     "candidates": ["NET.TRADE.PARTNER_GROWTH", "FP.CPI.TOTL.ZG"],
     "lags": {"NY.GDP.MKTP.KD.ZG": (1,)}},
]

STAGES = [
    ("entered the gauntlet", None),
    ("distinguishable from noise", "permutation"),
    ("generalises beyond its sample", "holdouts"),
    ("beats a simple baseline", "benchmark"),
]


def _records():  # type: ignore[no-untyped-def]
    store = ObservationStore("data/store")
    registry = IndicatorRegistry.load("data/registry/indicators.json")
    records = []
    for spec in SEARCHES:
        try:
            sl = build_slice(
                store, registry, [spec["target"], *spec["candidates"]],
                start=2015, end=2022, min_coverage=0.6,
            )
        except Exception:
            continue
        engine = HypothesisEngine(EngineConfig(
            target=IndicatorId(spec["target"]),
            candidates=tuple(IndicatorId(c) for c in spec["candidates"]),
            lags=spec.get("lags", {}),
            # Explicit, and matching the footnote: with PySR installed,
            # "auto" would silently switch backends and the runtime story.
            backend="exhaustive",
        ))
        result = engine.run(sl, RunContext(seed=0))
        for ev in result.evidence[:3]:
            cand = CandidateRelationship(
                ev.claim, ev.subject, (ev,), ev.scope,
                result.searched_alternatives,
            )
            records.append((spec["target"], ev.detail["expression"],
                            run_gauntlet(cand, sl, permutations=200)))
    return records


def build(mode: str = "light"):  # type: ignore[no-untyped-def]
    th = theme(mode)
    th.apply()
    p, t = th.palette, th.typography

    records = _records()
    if not records:
        raise SystemExit("no candidates to gauntlet -- is the store present?")

    # Walk each candidate down the fatality ladder and note where it stops.
    counts = [len(records), 0, 0, 0]
    died_at: dict[int, list[str]] = {1: [], 2: [], 3: []}
    survivors: list[str] = []
    for target, expr, rec in records:
        perm = rec.results.get("permutation")
        if perm is None or perm.outcome is Outcome.FAILED:
            died_at[1].append(expr)
            continue
        counts[1] += 1
        failed = set(rec.failed)
        if {"out_of_country", "out_of_time"} <= failed:
            died_at[2].append(expr)
            continue
        counts[2] += 1
        bench = rec.results.get("benchmark")
        if bench is not None and bench.outcome is Outcome.FAILED:
            died_at[3].append(expr)
            continue
        counts[3] += 1
        survivors.append(f"{target} ~ {expr}")

    fig, ax = plt.subplots(figsize=(th.layout.width, 3.9))
    ax.grid(False)
    ax.set_xlim(0, counts[0] * 1.52)
    ax.set_ylim(-0.7, len(STAGES) - 0.25)
    ax.invert_yaxis()
    for side in ("left", "right", "top", "bottom"):
        ax.spines[side].set_visible(False)
    ax.set_xticks([])
    ax.set_yticks([])

    for i, (label, _) in enumerate(STAGES):
        # The survivors so far, and behind them in muted the candidates that
        # started -- the funnel keeps its own history visible.
        ax.barh(i, counts[0], height=0.52, color=p.muted, alpha=0.35, zorder=1)
        ax.barh(i, counts[i], height=0.52, color=p.accent, zorder=2)
        ax.text(counts[i] + 0.15, i, str(counts[i]), va="center", ha="left",
                fontsize=t.label, fontweight="600", color=p.text_primary,
                family="monospace")
        ax.text(counts[0] * 1.51, i, label, va="center", ha="right",
                fontsize=t.label, color=p.text_secondary)
        if i > 0 and died_at[i]:
            lost = counts[i - 1] - counts[i]
            example = min(died_at[i], key=len)
            ax.text(
                0.08, i - 0.47,
                f"−{lost} here · e.g. {example[:52]}",
                va="center", ha="left", fontsize=t.annotation,
                color=p.critical if lost else p.text_muted, style="italic",
            )

    n_searches = len({tgt for tgt, _, _ in records})
    titles(
        ax,
        "Most candidates do not survive, by design",
        f"{counts[0]} Pareto-front candidates from {n_searches} real searches, "
        f"through the gauntlet's three fatal tests",
        theme=th,
    )
    if survivors:
        shown = "; ".join(survivors[:2])
        if len(shown) > 100:
            shown = shown[:100].rsplit(" ", 1)[0] + "…"
        ax.text(0.08, len(STAGES) - 0.55, f"survived: {shown}",
                fontsize=t.annotation, color=p.good, va="center",
                fontweight="600")
    footnote(
        fig,
        "Each search: countries x 2015-2022, exhaustive backend, seed 0. "
        "Permutation uses an entity-relabel null adjusted for search size;\n"
        "holdout coefficients are refit on the training side only. A candidate "
        "failing one holdout is not killed - the failure pattern is diagnostic.",
        theme=th,
    )
    return fig, th


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="light", choices=["light", "dark"])
    args = ap.parse_args()
    fig, _ = build(args.mode)
    print(f"wrote {save(fig, 'survivor-curve', mode=args.mode)}")


if __name__ == "__main__":
    main()
