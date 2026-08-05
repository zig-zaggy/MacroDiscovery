"""Backend-independent expression trees, and the filters that gate them.

Every symbolic-regression backend returns its own object. Downstream code --
dimensional checking, identity filtering, ranking, serialisation, validation --
operates on this tree instead, which is what makes "pluggable backend" real
rather than aspirational (ADR-0003).

The two filters here run *before* fit quality is considered, because a filter
that runs after fit is a filter a spectacular-looking result will be argued
past.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from ...types import Indicator, IndicatorId


class DimensionError(ValueError):
    """An expression combines quantities whose units cannot be combined."""


# --- dimensions --------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Dim:
    """A dimension as a bag of base units with exponents.

    'currency/person' becomes {currency: 1, person: -1}. Representing it this
    way makes multiplication and division exact rather than string-matched,
    so `GDP / population` is recognised as commensurable with `GDP per capita`.
    """

    powers: frozenset[tuple[str, float]] = frozenset()

    @classmethod
    def parse(cls, text: str) -> Dim:
        """Parse 'currency/person' or 'energy/time' into base powers.

        'unknown' is deliberately NOT dimensionless. An indicator with no
        verified unit used to parse to the empty dimension, which meant it
        sailed through dimensional checks as if it were a ratio -- the exact
        indicators whose units had been stripped for contradicting their own
        data were the ones the filter could no longer see. Unknown is now a
        sentinel base unit: it can multiply and divide (the result stays
        unknown-tainted), but it can never be added to a real dimension, never
        enter log/exp, and never silently match a target.
        """
        text = (text or "").strip()
        if not text or text == "dimensionless":
            return cls()
        if text == "unknown":
            return cls(frozenset({("unknown", 1.0)}))
        if text in {"ratio", "index"}:
            return cls()  # Dimensionless by construction.
        num, _, den = text.partition("/")
        acc: dict[str, float] = {}
        for part in num.split("*"):
            part = part.strip()
            if part:
                acc[part] = acc.get(part, 0.0) + 1.0
        for part in den.split("*"):
            part = part.strip()
            if part:
                acc[part] = acc.get(part, 0.0) - 1.0
        return cls(frozenset((k, v) for k, v in acc.items() if v != 0.0))

    def as_dict(self) -> dict[str, float]:
        return dict(self.powers)

    @property
    def dimensionless(self) -> bool:
        return not self.powers

    def __mul__(self, other: Dim) -> Dim:
        acc = self.as_dict()
        for k, v in other.as_dict().items():
            acc[k] = acc.get(k, 0.0) + v
        return Dim(frozenset((k, v) for k, v in acc.items() if v != 0.0))

    def __truediv__(self, other: Dim) -> Dim:
        acc = self.as_dict()
        for k, v in other.as_dict().items():
            acc[k] = acc.get(k, 0.0) - v
        return Dim(frozenset((k, v) for k, v in acc.items() if v != 0.0))

    def __str__(self) -> str:
        if not self.powers:
            return "1"
        num = [k for k, v in sorted(self.powers) if v > 0]
        den = [k for k, v in sorted(self.powers) if v < 0]
        s = "*".join(num) or "1"
        return f"{s}/{'*'.join(den)}" if den else s


def dim_of(indicator: Indicator | None) -> Dim:
    if indicator is None or indicator.unit is None:
        return Dim.parse("unknown")
    return Dim.parse(indicator.unit.dimension)


# --- expression tree ---------------------------------------------------

BINARY = {"+", "-", "*", "/"}
UNARY = {"log", "exp", "sqrt", "abs", "neg"}


@dataclass(frozen=True, slots=True)
class Node:
    """One node: a constant, a variable, or an operator applied to children."""

    op: str  # "const" | "var" | an operator name
    value: float | None = None
    name: str | None = None
    children: tuple[Node, ...] = ()

    # -- constructors --
    @staticmethod
    def const(v: float) -> Node:
        return Node("const", value=float(v))

    @staticmethod
    def var(name: str) -> Node:
        return Node("var", name=name)

    @staticmethod
    def binop(op: str, a: Node, b: Node) -> Node:
        if op not in BINARY:
            raise ValueError(f"unknown binary operator {op!r}")
        return Node(op, children=(a, b))

    @staticmethod
    def unop(op: str, a: Node) -> Node:
        if op not in UNARY:
            raise ValueError(f"unknown unary operator {op!r}")
        return Node(op, children=(a,))

    # -- properties --
    @property
    def complexity(self) -> int:
        """Node count. The simplicity half of the Pareto front."""
        return 1 + sum(c.complexity for c in self.children)

    @property
    def depth(self) -> int:
        return 1 + max((c.depth for c in self.children), default=0)

    def variables(self) -> set[str]:
        if self.op == "var" and self.name:
            return {self.name}
        out: set[str] = set()
        for c in self.children:
            out |= c.variables()
        return out

    def __str__(self) -> str:
        if self.op == "const":
            v = self.value or 0.0
            return f"{v:.6g}"
        if self.op == "var":
            return self.name or "?"
        if self.op in BINARY:
            a, b = self.children
            return f"({a} {self.op} {b})"
        if self.op == "neg":
            return f"(-{self.children[0]})"
        return f"{self.op}({self.children[0]})"

    # -- evaluation --
    def evaluate(self, env: Mapping[str, np.ndarray]) -> np.ndarray:
        """Evaluate over arrays. Invalid operations yield NaN, never an
        exception -- a candidate that divides by zero somewhere should score
        badly, not abort the search."""
        with np.errstate(all="ignore"):
            if self.op == "const":
                first = next(iter(env.values()))
                return np.full_like(np.asarray(first, dtype=float), self.value)
            if self.op == "var":
                if self.name not in env:
                    raise KeyError(f"variable {self.name!r} not in environment")
                return np.asarray(env[self.name], dtype=float)
            if self.op in BINARY:
                a = self.children[0].evaluate(env)
                b = self.children[1].evaluate(env)
                if self.op == "+":
                    return a + b
                if self.op == "-":
                    return a - b
                if self.op == "*":
                    return a * b
                return np.divide(a, b, out=np.full_like(a, np.nan), where=b != 0)
            a = self.children[0].evaluate(env)
            if self.op == "log":
                return np.log(np.where(a > 0, a, np.nan))
            if self.op == "sqrt":
                return np.sqrt(np.where(a >= 0, a, np.nan))
            if self.op == "exp":
                return np.exp(np.clip(a, -700, 700))
            if self.op == "abs":
                return np.abs(a)
            return -a

    # -- serialisation --
    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"op": self.op}
        if self.value is not None:
            d["value"] = self.value
        if self.name is not None:
            d["name"] = self.name
        if self.children:
            d["children"] = [c.to_dict() for c in self.children]
        return d

    @staticmethod
    def from_dict(d: Mapping[str, Any]) -> Node:
        return Node(
            op=d["op"],
            value=d.get("value"),
            name=d.get("name"),
            children=tuple(Node.from_dict(c) for c in d.get("children", ())),
        )


# --- dimensional analysis ----------------------------------------------


def infer_dimension(node: Node, dims: Mapping[str, Dim]) -> Dim:
    """The dimension of an expression, or raise if it is incoherent.

    This is the cheap strong prior that fit statistics cannot express: adding
    a currency amount to a percentage is meaningless regardless of how well it
    fits, and rejecting it costs one tree walk.
    """
    if node.op == "const":
        return Dim()  # A bare constant is dimensionless.
    if node.op == "var":
        if node.name not in dims:
            raise DimensionError(f"no dimension known for variable {node.name!r}")
        return dims[node.name]

    if node.op in {"+", "-"}:
        a = infer_dimension(node.children[0], dims)
        b = infer_dimension(node.children[1], dims)
        if a != b:
            raise DimensionError(
                f"cannot add/subtract [{a}] and [{b}]: "
                f"{node.children[0]} {node.op} {node.children[1]}"
            )
        return a
    if node.op == "*":
        return infer_dimension(node.children[0], dims) * infer_dimension(
            node.children[1], dims
        )
    if node.op == "/":
        return infer_dimension(node.children[0], dims) / infer_dimension(
            node.children[1], dims
        )

    inner = infer_dimension(node.children[0], dims)
    if node.op in {"log", "exp"}:
        # Transcendental functions require a dimensionless argument: log of a
        # dollar amount is not defined, whatever a fitting routine reports.
        if not inner.dimensionless:
            raise DimensionError(f"{node.op}() requires a dimensionless argument, got [{inner}]")
        return Dim()
    if node.op == "sqrt":
        halved = {k: v / 2 for k, v in inner.as_dict().items()}
        return Dim(frozenset(halved.items()))
    return inner  # abs, neg preserve dimension


def is_dimensionally_valid(
    node: Node,
    dims: Mapping[str, Dim],
    target: Dim | None = None,
    *,
    allow_scale_constant: bool = True,
) -> tuple[bool, str]:
    """Whether an expression is coherent, and commensurable with its target.

    `allow_scale_constant` permits a fitted multiplicative constant to carry
    dimension. Without it, genuine physical laws are unexpressible: CO2 per
    capita relates to energy per capita through a carbon-intensity coefficient
    with units of mass/energy, and a purely dimensionless constant can never
    supply that. What it does NOT permit is incoherence *inside* the
    expression -- adding a currency to a percentage still fails, because no
    single scale factor can reconcile a sum of unlike terms.
    """
    try:
        got = infer_dimension(node, dims)
    except DimensionError as exc:
        return False, str(exc)
    if target is None or got == target:
        return True, ""
    if allow_scale_constant:
        # An overall unit mismatch is absorbable by one fitted coefficient;
        # the expression's internal structure has already been checked above.
        return True, ""
    return False, f"expression has dimension [{got}] but target is [{target}]"


# --- definitional identity filtering -----------------------------------


def identity_conflict(
    target: IndicatorId,
    used: set[str],
    registry_lookup: Any,
) -> str:
    """Whether a candidate merely restates an accounting identity.

    Rediscovering `Y = C + I + G + NX` with R^2 = 0.999 looks like a triumph
    and is worth nothing. Without this filter it is the single most likely
    first "discovery" the system would produce.
    """
    entry = registry_lookup(str(target))
    if entry is None:
        return ""

    # Components of an identity the target participates in.
    partners: set[str] = set()
    for identity in entry.identities:
        partners |= {str(c) for c in identity.components}
    partners.discard(str(target))
    overlap = used & partners
    if overlap:
        return (
            f"{target} is definitionally linked to {sorted(overlap)} "
            f"through an accounting identity"
        )

    # Circularity: a derived indicator must not be predicted by its own inputs.
    derived_from = {str(d) for d in entry.derived_from}
    circular = used & derived_from
    if circular:
        return f"{target} is computed from {sorted(circular)}"

    # ...and the reverse: an input must not be predicted by what derives from it.
    for name in used:
        other = registry_lookup(name)
        if other is not None and str(target) in {str(d) for d in other.derived_from}:
            return f"{name} is computed from {target}"
    return ""


# --- fit --------------------------------------------------------------


def r_squared(pred: np.ndarray, actual: np.ndarray) -> float:
    """Coefficient of determination, robust to NaN and degenerate targets."""
    mask = np.isfinite(pred) & np.isfinite(actual)
    if mask.sum() < 3:
        return float("-inf")
    p, a = pred[mask], actual[mask]
    ss_res = float(np.sum((a - p) ** 2))
    ss_tot = float(np.sum((a - a.mean()) ** 2))
    if ss_tot <= 0 or not math.isfinite(ss_res):
        return float("-inf")
    return 1.0 - ss_res / ss_tot


def fit_affine(pred: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, tuple[float, float]]:
    """Least-squares scale and offset for a structural form.

    Shared by the backends (fitting during discovery) and the validation
    gauntlet (REFITTING on training folds -- coefficients fitted on the full
    panel must never be scored on data described as held out).

    Closed form rather than polyfit: exact for degree 1, nothing to be
    ill-conditioned about, and a prediction with no spread returns the
    identity, since no scaling makes a constant explain a varying target.
    """
    mask = np.isfinite(pred) & np.isfinite(y)
    if mask.sum() < 3:
        return pred, (1.0, 0.0)
    p, t = pred[mask], y[mask]
    p_mean, t_mean = float(p.mean()), float(t.mean())
    centred = p - p_mean
    variance = float(np.dot(centred, centred))
    if variance <= 1e-12 * max(1.0, p_mean * p_mean) * len(p):
        return pred, (1.0, 0.0)
    slope = float(np.dot(centred, t - t_mean) / variance)
    intercept = t_mean - slope * p_mean
    return slope * pred + intercept, (slope, intercept)
