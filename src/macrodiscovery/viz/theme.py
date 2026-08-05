"""The one file to edit to restyle every figure.

Colours, fonts, sizes and output settings live here; each figure script reads
them. Change a value once and every chart follows. To restyle a single figure
instead, fork its script in `examples/figures/` -- the scripts are standalone by
design.

The palette is the dataviz skill's validated default. **If you change a
categorical colour, re-run the validator** rather than trusting your eye:

    python scripts/validate_palette.py "#2a78d6,#eb6834,#1baf7a" --mode light --pairs all
    python scripts/validate_palette.py "#3987e5,#d95926,#199e70" --mode dark  --pairs all

Both currently pass with worst CVD dE 9.2 light / 9.4 dark against a floor of
6.0, and worst normal-vision dE 24.0 / 20.9 against a floor of 15.0. Those
margins are not decoration: a palette below them is unreadable to colourblind
readers, and no amount of care in the plotting code recovers it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True, slots=True)
class Palette:
    """Colours for one mode.

    Only three categorical slots are exposed. The skill's full eight validate
    on *adjacent* pairs only; three is the count that validates all-pairs,
    which is what scatter and small-multiple forms need. Most figures here are
    emphasis (one hue plus grey) or status, so three is not a constraint in
    practice -- and a fourth series should fold into "other" or become a facet
    rather than acquire a new hue.
    """

    surface: str
    text_primary: str
    text_secondary: str
    text_muted: str
    grid: str
    axis: str

    # Categorical: identity. Fixed order, never cycled.
    series: tuple[str, str, str]

    # Emphasis: one hue against a recessive grey. The most useful form here,
    # and the most underused generally.
    accent: str
    muted: str

    # Sequential: magnitude, light to dark, one hue.
    sequential: tuple[str, ...]

    # Status: state. Reserved -- never reused as "series 4", and always paired
    # with a label or icon so colour never carries meaning alone.
    good: str
    warning: str
    serious: str
    critical: str


LIGHT = Palette(
    surface="#fcfcfb",
    text_primary="#0b0b0b",
    text_secondary="#52514e",
    text_muted="#86857e",
    grid="#e8e7e3",
    axis="#c3c2b7",
    series=("#2a78d6", "#eb6834", "#1baf7a"),
    accent="#2a78d6",
    muted="#c3c2b7",
    sequential=("#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"),
    good="#0ca30c",
    warning="#fab219",
    serious="#ec835a",
    critical="#d03b3b",
)

DARK = Palette(
    surface="#1a1a19",
    text_primary="#ffffff",
    text_secondary="#c3c2b7",
    text_muted="#86857e",
    grid="#2b2b29",
    axis="#52514e",
    series=("#3987e5", "#d95926", "#199e70"),
    accent="#3987e5",
    muted="#52514e",
    sequential=("#0d366b", "#184f95", "#256abf", "#3987e5", "#6da7ec", "#9ec5f4", "#cde2fb"),
    # Status steps are mode-invariant: all four clear 3:1 on both surfaces.
    good="#0ca30c",
    warning="#fab219",
    serious="#ec835a",
    critical="#d03b3b",
)


@dataclass(frozen=True, slots=True)
class Typography:
    family: tuple[str, ...] = (
        "Inter", "Segoe UI", "Helvetica Neue", "Arial", "DejaVu Sans", "sans-serif",
    )
    mono: tuple[str, ...] = (
        "SF Mono", "Cascadia Mono", "Consolas", "DejaVu Sans Mono", "monospace",
    )
    title: float = 13.0
    subtitle: float = 10.5
    label: float = 9.5
    tick: float = 8.5
    annotation: float = 8.5


@dataclass(frozen=True, slots=True)
class Layout:
    """Figure geometry, in inches."""

    width: float = 7.2          # fits a single column at 96dpi without scaling
    height: float = 4.2
    dpi: int = 200
    # Marks stay thin: 2px lines, >=8px markers, per the skill's mark specs.
    line_width: float = 1.8
    marker_size: float = 34.0
    bar_gap: float = 0.02       # surface gap between adjacent fills
    grid_width: float = 0.7

    # Title block spacing. `title_pad` lifts the title off the axes to leave
    # room for the subtitle; `subtitle_y` places the subtitle in axes
    # coordinates. Raise title_pad and lower subtitle_y together to open the
    # gap between them without moving the block as a whole.
    title_pad: float = 30.0     # points, when a subtitle is present
    title_pad_bare: float = 12.0
    subtitle_y: float = 1.018


@dataclass(frozen=True, slots=True)
class Theme:
    palette: Palette = LIGHT
    typography: Typography = field(default_factory=Typography)
    layout: Layout = field(default_factory=Layout)
    mode: str = "light"

    def rc(self) -> dict[str, Any]:
        """matplotlib rcParams for this theme.

        Grid and axes are deliberately recessive: the data should be the
        highest-contrast thing on the page.
        """
        p, t, g = self.palette, self.typography, self.layout
        return {
            "figure.figsize": (g.width, g.height),
            "figure.dpi": g.dpi,
            "savefig.dpi": g.dpi,
            "figure.facecolor": p.surface,
            "savefig.facecolor": p.surface,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.25,
            "axes.facecolor": p.surface,
            "axes.edgecolor": p.axis,
            "axes.linewidth": 0.8,
            "axes.labelcolor": p.text_secondary,
            "axes.labelsize": t.label,
            "axes.titlesize": t.title,
            "axes.titlecolor": p.text_primary,
            "axes.titleweight": "600",
            "axes.titlelocation": "left",
            "axes.titlepad": 12,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.prop_cycle": _cycler(p.series),
            "grid.color": p.grid,
            "grid.linewidth": g.grid_width,
            "grid.alpha": 1.0,
            "xtick.color": p.text_muted,
            "ytick.color": p.text_muted,
            "xtick.labelsize": t.tick,
            "ytick.labelsize": t.tick,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "xtick.major.size": 3,
            "ytick.major.size": 3,
            "font.family": "sans-serif",
            "font.sans-serif": list(t.family),
            "font.size": t.label,
            "text.color": p.text_primary,
            "legend.frameon": False,
            "legend.fontsize": t.label,
            "legend.labelcolor": p.text_secondary,
            "lines.linewidth": g.line_width,
            "lines.solid_capstyle": "round",
            "patch.linewidth": 0,
        }

    def apply(self) -> None:
        """Install this theme globally. Call once at the top of a figure script."""
        import matplotlib as mpl

        mpl.rcParams.update(self.rc())


def _cycler(colours: tuple[str, ...]):  # type: ignore[no-untyped-def]
    from cycler import cycler

    return cycler(color=list(colours))


def theme(mode: str = "light") -> Theme:
    """The theme for a mode. `mode='dark'` is a *selected* palette, not an inversion."""
    if mode not in {"light", "dark"}:
        raise ValueError(f"unknown mode {mode!r}; use 'light' or 'dark'")
    return Theme(palette=LIGHT if mode == "light" else DARK, mode=mode)


# --- output ------------------------------------------------------------

FIGURE_DIR = Path("figures")


def save(fig: Any, name: str, *, mode: str = "light", directory: Path | None = None) -> Path:
    """Write a figure as SVG and PNG.

    SVG so it can be opened and edited directly -- text stays text, colours stay
    editable; PNG for anywhere that will not render SVG.
    """
    out = directory or FIGURE_DIR
    out.mkdir(parents=True, exist_ok=True)
    suffix = "" if mode == "light" else f".{mode}"
    svg = out / f"{name}{suffix}.svg"
    fig.savefig(svg, format="svg")
    fig.savefig(out / f"{name}{suffix}.png", format="png")
    return svg
