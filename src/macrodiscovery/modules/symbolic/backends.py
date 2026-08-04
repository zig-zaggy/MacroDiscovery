"""Symbolic regression backends.

Backends differ in search strategy, licensing and installation burden. The
protocol here keeps every one of them swappable, and each translates into the
backend-independent `Node` tree on the way out so downstream code never
depends on which one ran (ADR-0003).

Three are planned. **PySR** is the default for real work: its multi-objective
search over the accuracy/complexity Pareto front matches what this project
wants -- not the best-fitting expression but the simplest one that fits well
enough -- and it supports dimensional constraints natively. Its Julia
dependency makes it an optional extra. **gplearn** is the pure-Python
fallback. The **exhaustive** backend below is not for research: it exists so
the module's tests are fast, deterministic and dependency-free, and a test
suite that passes on it is evidence the abstraction is genuine rather than
PySR-shaped.
"""

from __future__ import annotations

import itertools
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from .expression import Dim, Node, is_dimensionally_valid, r_squared


@dataclass(frozen=True, slots=True)
class SearchSpec:
    """What a search may do.

    `dimensions` and `target_dimension` are passed to the backend rather than
    applied afterwards: where a backend can honour them natively the invalid
    space is never explored at all.
    """

    max_complexity: int = 12
    binary_ops: tuple[str, ...] = ("+", "-", "*", "/")
    unary_ops: tuple[str, ...] = ("log", "sqrt")
    populations: int = 15
    iterations: int = 40
    dimensions: Mapping[str, Dim] = field(default_factory=dict)
    target_dimension: Dim | None = None
    max_evaluations: int | None = None


@dataclass(frozen=True, slots=True)
class Expression:
    """A candidate returned by a backend, in backend-independent form.

    `coefficients` are the fitted (scale, offset) reconciling the structural
    form with the target. Scale may carry dimension -- a carbon-intensity
    coefficient is mass/energy -- which is what lets a physical law be
    expressed at all.
    """

    tree: Node
    fit: float           # In-sample R^2. A SCREENING statistic, never evidence.
    complexity: int
    backend: str
    coefficients: tuple[float, float] = (1.0, 0.0)

    def __str__(self) -> str:
        a, b = self.coefficients
        body = f"{self.tree}" if (a, b) == (1.0, 0.0) else f"{a:.4g}*{self.tree} + {b:.4g}"
        return f"{body}  [R2={self.fit:.4f}, complexity={self.complexity}]"


def _fit_affine(pred: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, tuple[float, float]]:
    """Least-squares scale and offset for a structural form."""
    mask = np.isfinite(pred) & np.isfinite(y)
    if mask.sum() < 3 or float(np.std(pred[mask])) == 0.0:
        return pred, (1.0, 0.0)
    a, b = np.polyfit(pred[mask], y[mask], 1)
    return a * pred + b, (float(a), float(b))


class SymbolicRegressionBackend(Protocol):
    name: str

    def available(self) -> bool: ...

    def search(
        self,
        X: Mapping[str, np.ndarray],
        y: np.ndarray,
        spec: SearchSpec,
        seed: int,
    ) -> tuple[list[Expression], int]:
        """Return (expressions, number of candidates evaluated).

        The evaluation count is not diagnostics: it propagates into
        `searched_alternatives` on any hypothesis built from the result,
        because a relationship selected from 10^7 candidates is a different
        epistemic object from one selected from 10.
        """
        ...


# --- exhaustive reference backend -------------------------------------


class ExhaustiveBackend:
    """Enumerates a small grammar exhaustively.

    Deliberately limited: single variables, ratios, products, and one level of
    unary transform. Not competitive for research, but it is deterministic and
    dependency-free, which makes it the right thing to test the interface and
    the filters against.
    """

    name = "exhaustive"

    def available(self) -> bool:
        return True

    def search(
        self,
        X: Mapping[str, np.ndarray],
        y: np.ndarray,
        spec: SearchSpec,
        seed: int,
    ) -> tuple[list[Expression], int]:
        names = sorted(X)
        results: list[Expression] = []
        evaluated = 0
        budget = spec.max_evaluations
        started = time.monotonic()

        def consider(tree: Node) -> None:
            nonlocal evaluated
            evaluated += 1
            if tree.complexity > spec.max_complexity:
                return
            # Dimensional coherence is checked BEFORE fit: a filter that runs
            # after fit is one a spectacular result will be argued past.
            if spec.dimensions:
                ok, _ = is_dimensionally_valid(tree, spec.dimensions, spec.target_dimension)
                if not ok:
                    return
            try:
                pred = tree.evaluate(X)
            except (KeyError, ValueError, FloatingPointError):
                return
            # Fit scale and offset. A structural form is a claim about SHAPE;
            # the coefficients are what a regression supplies, and without
            # fitting them a correct form scores as badly as a wrong one.
            pred, coeffs = _fit_affine(pred, y)
            score = r_squared(pred, y)
            if np.isfinite(score):
                results.append(
                    Expression(tree, score, tree.complexity, self.name, coefficients=coeffs)
                )

        for n in names:
            consider(Node.var(n))
            for u in spec.unary_ops:
                consider(Node.unop(u, Node.var(n)))

        for a, b in itertools.permutations(names, 2):
            if budget and evaluated > budget:
                break
            va, vb = Node.var(a), Node.var(b)
            for op in spec.binary_ops:
                if op in {"+", "*"} and a > b:
                    continue  # Commutative: enumerate one ordering only.
                consider(Node.binop(op, va, vb))

        # One more layer: (a op b) op c, kept small on purpose.
        if len(names) >= 3 and (not budget or evaluated < budget):
            for a, b, c in itertools.permutations(names, 3):
                if budget and evaluated > budget:
                    break
                inner = Node.binop("/", Node.var(a), Node.var(b))
                for op in ("*", "/", "+", "-"):
                    consider(Node.binop(op, inner, Node.var(c)))

        results.sort(key=lambda e: (-e.fit, e.complexity))
        _ = time.monotonic() - started
        return pareto_front(results), evaluated


def pareto_front(expressions: Sequence[Expression]) -> list[Expression]:
    """Keep expressions not dominated on both accuracy and complexity.

    The goal is never the best-fitting expression: it is the simplest one that
    fits well enough. An expression beaten by something both simpler and more
    accurate has nothing to offer.
    """
    best: list[Expression] = []
    for e in sorted(expressions, key=lambda x: (x.complexity, -x.fit)):
        if not best or e.fit > best[-1].fit + 1e-12:
            best.append(e)
    return best


# --- optional real backends -------------------------------------------


class PySRBackend:
    """PySR: the default for real work. Needs Julia, so it is an extra."""

    name = "pysr"

    def available(self) -> bool:
        try:
            import pysr  # noqa: F401
        except Exception:
            return False
        return True

    def search(
        self,
        X: Mapping[str, np.ndarray],
        y: np.ndarray,
        spec: SearchSpec,
        seed: int,
    ) -> tuple[list[Expression], int]:
        if not self.available():
            raise RuntimeError(
                "PySR is not installed. `pip install macrodiscovery[pysr]` "
                "(pulls in Julia), or use the gplearn or exhaustive backend."
            )
        import pandas as pd
        from pysr import PySRRegressor

        frame = pd.DataFrame({k: np.asarray(v, dtype=float) for k, v in X.items()})
        model = PySRRegressor(
            niterations=spec.iterations,
            populations=spec.populations,
            maxsize=spec.max_complexity,
            binary_operators=list(spec.binary_ops),
            unary_operators=[o for o in spec.unary_ops if o != "sqrt"] or None,
            deterministic=True,
            parallelism="serial",  # Determinism is a hard requirement.
            random_state=seed,
            progress=False,
            verbosity=0,
        )
        model.fit(frame, np.asarray(y, dtype=float))

        out: list[Expression] = []
        for _, row in model.equations_.iterrows():
            tree = _parse_sympy(row["sympy_format"], set(frame.columns))
            if tree is None:
                continue
            out.append(
                Expression(tree, float(row.get("score", 0.0)), int(row["complexity"]), self.name)
            )
        evaluated = int(spec.iterations * spec.populations * 1000)
        return pareto_front(out), evaluated


def _parse_sympy(expr: object, variables: set[str]) -> Node | None:
    """Translate a sympy expression into our tree.

    Returning None on anything unrecognised is deliberate: a silently
    mistranslated expression would be worse than a dropped one.
    """
    try:
        import sympy
    except ImportError:
        return None
    if expr is None:
        return None

    def walk(e: object) -> Node | None:
        if isinstance(e, sympy.Symbol):
            return Node.var(str(e)) if str(e) in variables else None
        if isinstance(e, sympy.Number):
            return Node.const(float(e))
        if isinstance(e, sympy.Add):
            parts = [walk(a) for a in e.args]
            if any(p is None for p in parts):
                return None
            acc = parts[0]
            for p in parts[1:]:
                acc = Node.binop("+", acc, p)  # type: ignore[arg-type]
            return acc
        if isinstance(e, sympy.Mul):
            parts = [walk(a) for a in e.args]
            if any(p is None for p in parts):
                return None
            acc = parts[0]
            for p in parts[1:]:
                acc = Node.binop("*", acc, p)  # type: ignore[arg-type]
            return acc
        if isinstance(e, sympy.Pow) and e.args[1] == -1:
            base = walk(e.args[0])
            return Node.binop("/", Node.const(1.0), base) if base else None
        if isinstance(e, sympy.log):
            inner = walk(e.args[0])
            return Node.unop("log", inner) if inner else None
        return None

    return walk(expr)


class GPLearnBackend:
    """gplearn: pure Python, no Julia, weaker search. The CI-friendly fallback."""

    name = "gplearn"

    def available(self) -> bool:
        try:
            import gplearn  # noqa: F401
        except Exception:
            return False
        return True

    def search(
        self,
        X: Mapping[str, np.ndarray],
        y: np.ndarray,
        spec: SearchSpec,
        seed: int,
    ) -> tuple[list[Expression], int]:
        raise NotImplementedError(
            "gplearn backend is planned; use 'exhaustive' or install PySR."
        )


_BACKENDS: dict[str, SymbolicRegressionBackend] = {
    "exhaustive": ExhaustiveBackend(),
    "pysr": PySRBackend(),
    "gplearn": GPLearnBackend(),
}


def get_backend(name: str = "auto") -> SymbolicRegressionBackend:
    """Resolve a backend by name; 'auto' prefers PySR when it is installed."""
    if name == "auto":
        for candidate in ("pysr", "exhaustive"):
            backend = _BACKENDS[candidate]
            if backend.available():
                return backend
        raise RuntimeError("no symbolic regression backend available")
    if name not in _BACKENDS:
        raise KeyError(f"unknown backend {name!r}; have {sorted(_BACKENDS)}")
    return _BACKENDS[name]
