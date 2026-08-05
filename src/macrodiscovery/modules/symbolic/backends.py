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

from .expression import Dim, Node, fit_affine, is_dimensionally_valid, r_squared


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


# Shared with the gauntlet, which must REFIT on training folds; the private
# name is kept as an alias so existing imports keep working.
_fit_affine = fit_affine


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


def pareto_front(
    expressions: Sequence[Expression], *, min_fit: float = 0.0
) -> list[Expression]:
    """Keep expressions not dominated on both accuracy and complexity.

    The goal is never the best-fitting expression: it is the simplest one that
    fits well enough. An expression beaten by something both simpler and more
    accurate has nothing to offer.

    `min_fit` excludes expressions with no explanatory power *before* the front
    is computed, and that ordering matters. A genetic search emits bare
    constants, which are complexity-1 and therefore undominated -- so a
    negative-R2 constant claims the front's first rung and hides the simplest
    expression that actually explains something. Filtering afterwards leaves a
    front with a hole in it rather than a shorter front.
    """
    usable = [e for e in expressions if np.isfinite(e.fit) and e.fit > min_fit]
    best: list[Expression] = []
    for e in sorted(usable, key=lambda x: (x.complexity, -x.fit)):
        if not best or e.fit > best[-1].fit + 1e-12:
            best.append(e)
    return best


# --- optional real backends -------------------------------------------


def _register_julia_dlls() -> None:
    """Windows: make Julia's DLLs resolvable before juliacall loads.

    Python 3.8+ calls SetDefaultDllDirectories, which EXCLUDES PATH from
    dependent-DLL resolution -- so libjulia loads but its own dependencies
    (libpcre2-8 first among them) do not, and the failure is a fatal abort
    inside Julia's init, not a catchable ImportError. Registering the bin
    directory via os.add_dll_directory is the sanctioned fix.
    """
    import os
    import sys

    if sys.platform != "win32":
        return
    try:
        import juliapkg

        bindir = os.path.dirname(juliapkg.executable())
        if os.path.isdir(bindir):
            os.add_dll_directory(bindir)
    except Exception:
        # No juliapkg or no Julia yet: pysr's own import will report it.
        pass


class PySRBackend:
    """PySR: the default for real work. Needs Julia, so it is an extra."""

    name = "pysr"

    def available(self) -> bool:
        try:
            _register_julia_dlls()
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
        import tempfile

        import pandas as pd

        _register_julia_dlls()
        from pysr import PySRRegressor

        names = sorted(X)
        # PySR only accepts identifier-shaped variable names, and indicator
        # ids are full of dots (NE.EXP.GNFS.ZS). Search under safe tokens and
        # translate back on the way out.
        safe_to_real = {f"x{i}": n for i, n in enumerate(names)}
        frame = pd.DataFrame(
            {s: np.asarray(X[real], dtype=float) for s, real in safe_to_real.items()}
        )
        target = np.asarray(y, dtype=float)
        mask = np.isfinite(frame.to_numpy()).all(axis=1) & np.isfinite(target)
        if mask.sum() < 10:
            return [], 0
        frame, target = frame[mask], target[mask]

        with tempfile.TemporaryDirectory(prefix="pysr-") as tmp:
            model = PySRRegressor(
                niterations=spec.iterations,
                populations=spec.populations,
                maxsize=spec.max_complexity,
                binary_operators=list(spec.binary_ops),
                unary_operators=list(spec.unary_ops) or None,
                deterministic=True,
                parallelism="serial",  # Determinism is a hard requirement.
                random_state=seed,
                progress=False,
                verbosity=0,
                # Hall-of-fame files go to a scratch dir, not the caller's cwd.
                output_directory=tmp,
            )
            model.fit(frame, target)
            equations = model.equations_

        env = {
            real: frame[s].to_numpy(dtype=float)
            for s, real in safe_to_real.items()
        }
        seen: dict[str, Expression] = {}
        for _, row in equations.iterrows():
            tree = _parse_sympy(row["sympy_format"], safe_to_real)
            if tree is None:
                # A silently mistranslated expression would be worse than a
                # dropped one; None means the translator refused.
                continue
            if tree.complexity > spec.max_complexity:
                continue
            # The dimensional filter applies to every backend. PySR could in
            # principle honour units natively, but until that is wired the
            # post-filter keeps its output held to the same standard.
            if spec.dimensions:
                ok, _ = is_dimensionally_valid(
                    tree, spec.dimensions, spec.target_dimension
                )
                if not ok:
                    continue
            key = str(tree)
            if key in seen:
                continue
            try:
                pred = tree.evaluate(env)
            except (KeyError, ValueError, FloatingPointError):
                continue
            # Score as every other backend scores: refit affine, report R^2.
            # PySR's own `score` column is its model-selection statistic, not
            # a fit, and mixing the two would make backends incomparable.
            pred, coeffs = _fit_affine(pred, target)
            score = r_squared(pred, target)
            if np.isfinite(score):
                seen[key] = Expression(
                    tree, score, tree.complexity, self.name, coefficients=coeffs
                )

        # PySR does not report an exact evaluation count; this is its own
        # documented estimate of mutations per cycle. Deliberately generous --
        # overstating the search size RAISES the permutation bar, which errs
        # against the discovery rather than for it.
        evaluated = int(spec.iterations * spec.populations * 1000)
        return pareto_front(list(seen.values())), evaluated


def _parse_sympy(
    expr: object, variables: Mapping[str, str] | set[str]
) -> Node | None:
    """Translate a sympy expression into our tree.

    `variables` maps the symbol names sympy uses to the real indicator ids
    (a plain set means the two coincide). Returning None on anything
    unrecognised is deliberate: a silently mistranslated expression would be
    worse than a dropped one.
    """
    try:
        import sympy
    except ImportError:
        return None
    if expr is None:
        return None
    rename = (
        dict(variables) if isinstance(variables, Mapping)
        else {v: v for v in variables}
    )

    def walk(e: object) -> Node | None:
        if isinstance(e, sympy.Symbol):
            real = rename.get(str(e))
            return Node.var(real) if real is not None else None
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
        if isinstance(e, sympy.Pow):
            base = walk(e.args[0])
            if base is None:
                return None
            exponent = e.args[1]
            # sympy writes division as x**-1 and sqrt as x**(1/2); small
            # integer powers unroll into multiplication. Anything else --
            # fractional, symbolic, large -- is refused rather than
            # approximated.
            if exponent == -1:
                return Node.binop("/", Node.const(1.0), base)
            if exponent == sympy.Rational(1, 2):
                return Node.unop("sqrt", base)
            if exponent == sympy.Rational(-1, 2):
                return Node.binop("/", Node.const(1.0), Node.unop("sqrt", base))
            if isinstance(exponent, sympy.Integer) and 2 <= int(exponent) <= 3:
                acc = base
                for _ in range(int(exponent) - 1):
                    acc = Node.binop("*", acc, base)
                return acc
            if isinstance(exponent, sympy.Integer) and -3 <= int(exponent) <= -2:
                acc = base
                for _ in range(-int(exponent) - 1):
                    acc = Node.binop("*", acc, base)
                return Node.binop("/", Node.const(1.0), acc)
            return None
        if isinstance(e, sympy.log):
            inner = walk(e.args[0])
            return Node.unop("log", inner) if inner else None
        if isinstance(e, sympy.Abs):
            inner = walk(e.args[0])
            return Node.unop("abs", inner) if inner else None
        return None

    return walk(expr)


class GPLearnBackend:
    """gplearn: genetic programming in pure Python, no Julia.

    The practical middle ground. The exhaustive backend enumerates a tiny
    grammar and cannot find anything it was not told to look for; PySR searches
    properly but drags in a Julia toolchain. gplearn is 40kB on top of
    scikit-learn and does a real evolutionary search.

    One semantic caveat worth knowing: gplearn's division is *protected* --
    it returns 1.0 where the denominator is near zero rather than NaN. A
    candidate that divides by something vanishing therefore scores as though it
    did not, which makes the dimensional filter and the gauntlet matter more
    here than for the exhaustive backend.
    """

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
        if not self.available():
            raise RuntimeError(
                "gplearn is not installed. `pip install gplearn` (pure Python, "
                "no Julia), or use the exhaustive backend."
            )
        from gplearn.genetic import SymbolicRegressor

        names = sorted(X)
        matrix = np.column_stack([np.asarray(X[n], dtype=float) for n in names])
        target = np.asarray(y, dtype=float)

        mask = np.isfinite(matrix).all(axis=1) & np.isfinite(target)
        if mask.sum() < 10:
            return [], 0
        matrix, target = matrix[mask], target[mask]

        # gplearn's operator names differ from ours, and its protected division
        # returns 1.0 rather than NaN where the denominator is near zero. That
        # is a real semantic difference, recorded here rather than hidden: a
        # candidate that divides by something vanishing scores as if it did
        # not, so the dimensional and validation filters carry more weight for
        # this backend than for the exhaustive one.
        function_set = tuple(
            _GPLEARN_OPS[op] for op in (*spec.binary_ops, *spec.unary_ops)
            if op in _GPLEARN_OPS
        )

        model = SymbolicRegressor(
            population_size=max(200, spec.populations * 40),
            generations=max(5, spec.iterations // 4),
            function_set=function_set,
            parsimony_coefficient=0.01,  # Penalise size: simplest adequate form.
            random_state=seed,           # Determinism is a hard requirement.
            n_jobs=1,                    # Parallel runs are not reproducible.
            verbose=0,
        )
        model.fit(matrix, target)

        # Collect the whole final population, not only the winner: the Pareto
        # front is the output, and a slightly worse but far simpler expression
        # is often the more interesting one.
        seen: dict[str, Expression] = {}
        evaluated = 0
        for generation in getattr(model, "_programs", []):
            for program in generation:
                if program is None:
                    continue
                evaluated += 1
                tree = _from_gplearn(program, names)
                if tree is None or tree.complexity > spec.max_complexity:
                    continue
                if spec.dimensions:
                    ok, _ = is_dimensionally_valid(
                        tree, spec.dimensions, spec.target_dimension
                    )
                    if not ok:
                        continue
                key = str(tree)
                if key in seen:
                    continue
                try:
                    pred = tree.evaluate({n: matrix[:, i] for i, n in enumerate(names)})
                except (KeyError, ValueError, FloatingPointError):
                    continue
                pred, coeffs = _fit_affine(pred, target)
                score = r_squared(pred, target)
                if np.isfinite(score):
                    seen[key] = Expression(
                        tree, score, tree.complexity, self.name, coefficients=coeffs
                    )

        return pareto_front(list(seen.values())), evaluated


# gplearn operator names -> ours. Only those with an exact counterpart are
# offered: gplearn's `inv`, `max` and `min` have no node in our grammar, and
# translating them approximately would misreport what was actually fitted.
_GPLEARN_OPS = {
    "+": "add", "-": "sub", "*": "mul", "/": "div",
    "sqrt": "sqrt", "log": "log", "abs": "abs", "neg": "neg",
}
_FROM_GPLEARN = {
    "add": "+", "sub": "-", "mul": "*", "div": "/",
    "sqrt": "sqrt", "log": "log", "abs": "abs", "neg": "neg",
}


def _from_gplearn(program: object, names: Sequence[str]) -> Node | None:
    """Translate a gplearn program into our backend-independent tree.

    gplearn stores a program as a prefix-order list of `_Function` objects and
    integer variable indices (or float constants). Returning None on anything
    unrecognised is deliberate: a silently mistranslated expression would be
    worse than a dropped one, because it would be validated as something it is
    not.
    """
    items = list(getattr(program, "program", []))
    if not items:
        return None

    position = 0

    def build() -> Node | None:
        nonlocal position
        if position >= len(items):
            return None
        item = items[position]
        position += 1

        if isinstance(item, int):
            if not 0 <= item < len(names):
                return None
            return Node.var(names[item])
        if isinstance(item, float):
            return Node.const(item)

        name = getattr(item, "name", None)
        arity = getattr(item, "arity", None)
        op = _FROM_GPLEARN.get(str(name))
        if op is None or arity is None:
            return None
        children = [build() for _ in range(int(arity))]
        if any(c is None for c in children):
            return None
        if int(arity) == 2:
            return Node.binop(op, children[0], children[1])  # type: ignore[arg-type]
        return Node.unop(op, children[0])  # type: ignore[arg-type]

    tree = build()
    # A partially-consumed program means the translation lost its place.
    return tree if tree is not None and position == len(items) else None


_BACKENDS: dict[str, SymbolicRegressionBackend] = {
    "exhaustive": ExhaustiveBackend(),
    "pysr": PySRBackend(),
    "gplearn": GPLearnBackend(),
}


def get_backend(name: str = "auto") -> SymbolicRegressionBackend:
    """Resolve a backend by name; 'auto' prefers PySR when it is installed."""
    if name == "auto":
        # Best available, in order of search quality.
        for candidate in ("pysr", "gplearn", "exhaustive"):
            backend = _BACKENDS[candidate]
            if backend.available():
                return backend
        raise RuntimeError("no symbolic regression backend available")
    if name not in _BACKENDS:
        raise KeyError(f"unknown backend {name!r}; have {sorted(_BACKENDS)}")
    return _BACKENDS[name]
