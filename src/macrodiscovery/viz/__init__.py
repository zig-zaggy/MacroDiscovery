"""Figures: a shared theme plus standalone scripts.

`theme.py` is the one file to edit to restyle everything. Each figure lives as
a standalone script in `examples/figures/`, so forking one to tweak a single
chart never touches the others.
"""

from .helpers import footnote, label_point, status_colour, thousands, titles
from .theme import DARK, LIGHT, Theme, save, theme

__all__ = [
    "DARK", "LIGHT", "Theme", "footnote", "label_point",
    "save", "status_colour", "theme", "thousands", "titles",
]
