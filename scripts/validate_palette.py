"""Palette validator — a faithful Python port of the dataviz skill's checker.

Node is not installed here, and the skill is emphatic that palette safety is
computed rather than eyeballed. The maths below is the same: Machado, Oliveira &
Fernandes (2009) CVD transforms at severity 1.0 applied in linear RGB, distances
as Euclidean OKLab x100, WCAG contrast against the chart surface.

    python scripts/validate_palette.py "#2a78d6,#eb6834,#1baf7a" --mode light --pairs all

Thresholds, from the skill:
  chroma floor        OKLCH C >= 0.10
  CVD target/floor    dE >= 8.0 target, 6.0 hard floor (min of protan/deutan)
  normal-vision floor dE >= 15.0  -- a hard FAIL, not excusable by secondary encoding
  contrast            >= 3.0 vs surface; below that is a documented relief case
                      (visible labels or a table view), not a silent pass
"""

from __future__ import annotations

import argparse
import itertools
import math

CHROMA_FLOOR = 0.10
CVD_TARGET, CVD_FLOOR = 8.0, 6.0
NORMAL_FLOOR = 15.0
CONTRAST_MIN = 3.0
LIGHT_BAND = (0.45, 0.75)  # OKLCH L band for a light surface
DARK_BAND = (0.48, 0.80)

DEFAULT_SURFACE = {"light": "#fcfcfb", "dark": "#1a1a19"}

MACHADO = {
    "protan": ((0.152286, 1.052583, -0.204868),
               (0.114503, 0.786281, 0.099216),
               (-0.003882, -0.048116, 1.051998)),
    "deutan": ((0.367322, 0.860646, -0.227968),
               (0.280085, 0.672501, 0.047413),
               (-0.011820, 0.042940, 0.968881)),
    "tritan": ((1.255528, -0.076749, -0.178779),
               (-0.078411, 0.930809, 0.147602),
               (0.004733, 0.691367, 0.303900)),
}


def _hex_to_srgb(h: str) -> tuple[float, float, float]:
    h = h.strip().lstrip("#")
    return tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))  # type: ignore[return-value]


def _s2lin(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _lin(h: str) -> tuple[float, float, float]:
    return tuple(_s2lin(c) for c in _hex_to_srgb(h))  # type: ignore[return-value]


def _rel_lum(h: str) -> float:
    r, g, b = _lin(h)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast(a: str, b: str) -> float:
    hi, lo = sorted((_rel_lum(a), _rel_lum(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


def _oklab_from_lin(rgb: tuple[float, float, float]) -> tuple[float, float, float]:
    r, g, b = rgb
    lms_l = math.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b)
    lms_m = math.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b)
    lms_s = math.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b)
    return (
        0.2104542553 * lms_l + 0.7936177850 * lms_m - 0.0040720468 * lms_s,
        1.9779984951 * lms_l - 2.4285922050 * lms_m + 0.4505937099 * lms_s,
        0.0259040371 * lms_l + 0.7827717662 * lms_m - 0.8086757660 * lms_s,
    )


def oklch(h: str) -> tuple[float, float]:
    lightness, a, b = _oklab_from_lin(_lin(h))
    return lightness, math.hypot(a, b)


def _simulate(h: str, kind: str) -> tuple[float, float, float]:
    r, g, b = _lin(h)
    m = MACHADO[kind]
    return tuple(  # type: ignore[return-value]
        min(1.0, max(0.0, m[i][0] * r + m[i][1] * g + m[i][2] * b)) for i in range(3)
    )


def delta_e(h1: str, h2: str, kind: str | None = None) -> float:
    a = _oklab_from_lin(_simulate(h1, kind) if kind else _lin(h1))
    b = _oklab_from_lin(_simulate(h2, kind) if kind else _lin(h2))
    return 100 * math.dist(a, b)


def validate(
    palette: list[str], *, mode: str = "light", surface: str | None = None,
    pairs: str = "adjacent",
) -> int:
    surface = surface or DEFAULT_SURFACE[mode]
    band = LIGHT_BAND if mode == "light" else DARK_BAND
    pairlist = (
        list(itertools.combinations(range(len(palette)), 2))
        if pairs == "all"
        else [(i, i + 1) for i in range(len(palette) - 1)]
    )
    failures = 0

    print(f"palette: {len(palette)} slots | mode={mode} surface={surface} pairs={pairs}\n")

    print(f"{'slot':<6}{'hex':<10}{'L':>7}{'C':>8}{'contrast':>10}  band")
    for i, h in enumerate(palette, 1):
        lightness, chroma = oklch(h)
        ratio = contrast(h, surface)
        notes = []
        if not band[0] <= lightness <= band[1]:
            notes.append(f"L outside {band}")
        if chroma < CHROMA_FLOOR:
            notes.append(f"C<{CHROMA_FLOOR}")
            failures += 1
        if ratio < CONTRAST_MIN:
            notes.append(f"contrast<{CONTRAST_MIN} (relief: labels or table)")
        print(f"{i:<6}{h:<10}{lightness:>7.3f}{chroma:>8.3f}{ratio:>10.2f}  "
              f"{'; '.join(notes) or 'ok'}")

    print(f"\n{'pair':<14}{'normal':>9}{'protan':>9}{'deutan':>9}{'tritan':>9}  verdict")
    worst_normal, worst_cvd = 99.0, 99.0
    for i, j in pairlist:
        a, b = palette[i], palette[j]
        normal = delta_e(a, b)
        prot, deut, trit = (delta_e(a, b, k) for k in ("protan", "deutan", "tritan"))
        cvd = min(prot, deut)
        worst_normal, worst_cvd = min(worst_normal, normal), min(worst_cvd, cvd)

        if normal < NORMAL_FLOOR:
            verdict, bad = f"FAIL normal<{NORMAL_FLOOR}", True
        elif cvd < CVD_FLOOR:
            verdict, bad = f"FAIL cvd<{CVD_FLOOR}", True
        elif cvd < CVD_TARGET:
            verdict, bad = "WARN cvd 6-8 (needs secondary encoding)", False
        else:
            verdict, bad = "pass", False
        failures += bad
        print(f"{i + 1}-{j + 1:<12}{normal:>9.1f}{prot:>9.1f}{deut:>9.1f}{trit:>9.1f}  {verdict}")

    print(f"\nworst normal-vision dE {worst_normal:.1f} (floor {NORMAL_FLOOR})")
    print(f"worst CVD dE          {worst_cvd:.1f} (target {CVD_TARGET}, floor {CVD_FLOOR})")
    print("RESULT:", "PASS" if failures == 0 else f"FAIL ({failures} hard failures)")
    return failures


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("palette", help="comma-separated hex colours")
    ap.add_argument("--mode", default="light", choices=["light", "dark"])
    ap.add_argument("--surface")
    ap.add_argument("--pairs", default="adjacent", choices=["adjacent", "all"])
    args = ap.parse_args()
    colours = [c.strip() for c in args.palette.split(",") if c.strip()]
    return 1 if validate(
        colours, mode=args.mode, surface=args.surface, pairs=args.pairs
    ) else 0


if __name__ == "__main__":
    raise SystemExit(main())
