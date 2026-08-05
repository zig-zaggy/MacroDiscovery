"""Figure: a candidate's validation record as a small multiple.

The gauntlet has no aggregate score, deliberately -- one number would be gamed
by whichever test is cheapest to pass, and it would hide the *pattern* of
failures, which is the informative part. So the figure has to make the pattern
readable as a shape.

Each test is a row: the metric as a bar, the baseline it must beat as a tick,
and the verdict as a status-coloured label. Status colour never carries the
verdict alone -- every row is written out in words.

    python examples/figures/gauntlet_card.py [--mode dark] [--backend gplearn]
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
from macrodiscovery.validation.gauntlet import promote, refutation_for, run_gauntlet
from macrodiscovery.viz import footnote, save, status_colour, theme, titles

TARGET = "EN.GHG.CO2.PC.CE.AR5"
CANDIDATES = ["EG.USE.PCAP.KG.OE", "NY.GDP.PCAP.CD", "EG.FEC.RNEW.ZS"]

# Ordered as the argument runs, not alphabetically: permutation is the floor,
# the holdouts test generalisation, the benchmark asks whether it beat what we
# already had, and bootstrap asks whether the sample carries it.
ORDER = ["permutation", "out_of_country", "out_of_time", "benchmark", "bootstrap",
         "alternative_source", "expert_review"]

def _fit(text: str, limit: int) -> str:
    """Trim on a word boundary. A summary cut mid-word reads as a rendering
    bug and costs the reader the one clause that explained the verdict."""
    if len(text) <= limit:
        return text
    cut = text[:limit].rsplit(" ", 1)[0]
    return f"{cut}…"


READABLE = {
    "permutation": "Permutation",
    "out_of_country": "Held-out countries",
    "out_of_time": "Held-out years",
    "benchmark": "Beats a baseline",
    "bootstrap": "Bootstrap stability",
    "alternative_source": "Second source",
    "expert_review": "Expert review",
}


def build(mode: str = "light", backend: str = "exhaustive"):  # type: ignore[no-untyped-def]
    th = theme(mode)
    th.apply()
    p, t = th.palette, th.typography

    store = ObservationStore("data/store")
    registry = IndicatorRegistry.load("data/registry/indicators.json")
    sl = build_slice(store, registry, [TARGET, *CANDIDATES],
                     start=2015, end=2022, min_coverage=0.7)

    engine = HypothesisEngine(EngineConfig(
        target=IndicatorId(TARGET),
        candidates=tuple(IndicatorId(c) for c in CANDIDATES),
        backend=backend,
    ))
    result = engine.run(sl, RunContext(seed=0))
    best = max(result.evidence, key=lambda e: e.detail["r2_in_sample"])
    candidate = CandidateRelationship(
        best.claim, best.subject, (best,), best.scope, result.searched_alternatives
    )
    record = run_gauntlet(candidate, sl, permutations=200)
    hypothesis = promote(candidate, record, refutation_for(best))

    rows = [(k, record.results[k]) for k in ORDER if k in record.results]

    fig, ax = plt.subplots(figsize=(th.layout.width, 0.46 * len(rows) + 2.0))
    ax.set_axisbelow(True)
    ax.grid(False)
    ax.set_xlim(0, 1)
    ax.set_ylim(-1.0, len(rows) + 0.15)
    ax.invert_yaxis()
    for side in ("left", "right", "top", "bottom"):
        ax.spines[side].set_visible(False)
    ax.set_xticks([])
    ax.set_yticks([])

    scorable = [r.metric for _, r in rows if r.metric is not None]
    ceiling = max([*scorable, 1.0]) if scorable else 1.0

    for y, (key, res) in enumerate(rows):
        colour = status_colour(res.outcome.value, th)
        ax.text(0.0, y, READABLE.get(key, key), va="center", ha="left",
                fontsize=t.label, color=p.text_primary)

        if res.metric is None:
            # A skipped test is recorded, never omitted: an absent test must
            # not read as a passed one.
            ax.text(0.26, y, res.outcome.value, va="center", ha="left",
                    fontsize=t.annotation, color=p.text_muted, style="italic")
            ax.text(0.44, y, _fit(res.summary, 58), va="center", ha="left",
                    fontsize=t.annotation, color=p.text_muted)
            continue

        # Bars are drawn on a shared scale so rows are comparable at a glance,
        # clipped at zero: a negative R2 means "worse than the mean", and its
        # magnitude is not informative.
        width = max(0.0, min(res.metric, ceiling)) / ceiling * 0.30
        # Fills sit back so the type stays the loudest thing on the row; the
        # verdict word carries the status colour at full strength.
        ax.barh(y, width, left=0.26, height=0.34, color=colour, alpha=0.30, zorder=2)
        ax.barh(y, width, left=0.26, height=0.34, facecolor="none",
                edgecolor=colour, linewidth=1.2, zorder=3)

        if res.baseline is not None:
            # Clamped inside the track. A baseline above the bar's own ceiling
            # would otherwise be drawn past the track and collide with the
            # value text -- which happens on exactly the row that matters, the
            # one where a baseline beat the candidate.
            fraction = max(0.0, min(res.baseline, ceiling)) / ceiling
            mark = 0.26 + fraction * 0.30
            ax.plot([mark, mark], [y - 0.24, y + 0.24],
                    color=p.text_primary, linewidth=1.8, zorder=4)

        ax.text(0.66, y, f"{res.metric:6.3f}", va="center", ha="right",
                fontsize=t.annotation, color=p.text_primary, family="monospace")
        ax.text(0.69, y, res.outcome.value, va="center", ha="left",
                fontsize=t.annotation, color=colour, fontweight="600")
        ax.text(0.82, y, _fit(res.summary, 44), va="center", ha="left",
                fontsize=t.annotation, color=p.text_secondary)

    verdict = (
        "PROMOTED to hypothesis" if hypothesis
        else f"NOT PROMOTED — {record.fatal_failure}"
    )
    titles(
        ax,
        "Five attempts to kill one candidate",
        f"{best.detail['expression']} · {sl.n_entities} countries "
        f"{sl.scope.year_min}–{sl.scope.year_max} · "
        f"{result.searched_alternatives:,} expressions searched",
        theme=th,
    )
    ax.text(0.26, -0.85, "bar = achieved      tick = baseline it must beat",
            va="center", ha="left", fontsize=t.annotation, color=p.text_muted)
    ax.text(0.0, len(rows) - 0.30, verdict, va="center", ha="left",
            fontsize=t.label, fontweight="600",
            color=p.good if hypothesis else p.critical)

    footnote(
        fig,
        "No aggregate score by design: a single number would be gamed by the "
        "cheapest test to pass and would hide the failure pattern, which is the "
        f"informative part. Dataset {sl.dataset_version}.",
        theme=th,
    )
    return fig, th


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="light", choices=["light", "dark"])
    ap.add_argument("--backend", default="exhaustive")
    args = ap.parse_args()
    fig, _ = build(args.mode, args.backend)
    print(f"wrote {save(fig, 'gauntlet-card', mode=args.mode)}")


if __name__ == "__main__":
    main()
