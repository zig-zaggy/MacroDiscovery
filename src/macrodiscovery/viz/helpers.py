"""Shared chart furniture.

Small pieces every figure needs -- titles, direct labels, footnotes -- kept here
so a figure script is about its data rather than its scaffolding. Anything
specific to one chart belongs in that chart's script, not here.
"""

from __future__ import annotations

from typing import Any

from .theme import Theme


def titles(ax: Any, title: str, subtitle: str | None = None, *, theme: Theme) -> None:
    """Left-aligned title with an optional subtitle carrying the caveat.

    The subtitle is where scope and limitation go. A chart whose caveat lives
    only in surrounding prose gets separated from it the moment someone
    screenshots the figure.
    """
    p, t, g = theme.palette, theme.typography, theme.layout
    ax.set_title(
        title, loc="left",
        pad=g.title_pad if subtitle else g.title_pad_bare,
        fontsize=t.title, color=p.text_primary, fontweight="600",
    )
    if subtitle:
        ax.text(0, g.subtitle_y, subtitle, transform=ax.transAxes,
                fontsize=t.subtitle, color=p.text_secondary, va="bottom", ha="left")


def footnote(fig: Any, text: str, *, theme: Theme) -> None:
    """Provenance line. Every figure carries where its numbers came from."""
    fig.text(0.005, -0.02, text, fontsize=theme.typography.annotation,
             color=theme.palette.text_muted, ha="left", va="top")


def label_point(
    ax: Any, x: float, y: float, text: str, *, theme: Theme,
    colour: str | None = None, dx: float = 6, dy: float = 0,
    weight: str = "normal", ha: str = "left",
) -> None:
    """Direct-label one mark.

    Selective by design: a number on every point is noise. Label the endpoints,
    the outliers, and the thing the chart is about.
    """
    ax.annotate(
        text, (x, y), textcoords="offset points", xytext=(dx, dy),
        fontsize=theme.typography.annotation,
        color=colour or theme.palette.text_secondary,
        va="center", ha=ha, fontweight=weight,
    )


def despine(ax: Any, *, left: bool = False, bottom: bool = False) -> None:
    for side, drop in (("left", left), ("bottom", bottom)):
        ax.spines[side].set_visible(not drop)


def thousands(value: float, _pos: int = 0) -> str:
    """Axis formatter: 1.2B, 340M, 15k."""
    for scale, suffix in ((1e12, "T"), (1e9, "B"), (1e6, "M"), (1e3, "k")):
        if abs(value) >= scale:
            return f"{value / scale:,.4g}{suffix}"
    return f"{value:,.4g}"


def tabular(ax: Any) -> None:
    """Line digits up in columns wherever they are compared."""
    for label in (*ax.get_xticklabels(), *ax.get_yticklabels()):
        label.set_fontfamily("monospace")


def status_colour(outcome: str, theme: Theme) -> str:
    """Map a gauntlet outcome to its reserved status colour.

    Status colours are never reused as series colours, and every use here is
    paired with a written label -- colour alone must not carry the verdict.
    """
    p = theme.palette
    return {
        "passed": p.good,
        "failed": p.critical,
        "inconclusive": p.warning,
        "skipped": p.text_muted,
    }.get(outcome, p.text_muted)
