"""Dense constrained fits for explicit and homogeneous field equations."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any

import numpy as np


class SharedExpressionCache:
    """Cache normalized expression trees and repeated feature evaluations."""
    def __init__(self):
        self._norm = {}
        self._features = {}

    def normalize(self, expr: Any) -> Any:
        key = json.dumps(expr, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        if key in self._norm:
            return self._norm[key]
        if isinstance(expr, list) and expr:
            op, *args = expr
            args = [self.normalize(a) for a in args]
            if op in {"Mul", "Add"}:
                args = sorted(args, key=lambda x: json.dumps(x, sort_keys=True, ensure_ascii=False))
            out = [op, *args]
        else:
            out = expr
        self._norm[key] = out
        return out

    def feature(self, key: str, fn):
        if key not in self._features:
            self._features[key] = fn()
        return self._features[key]


def _array(x, name, ndim):
    if np.iscomplexobj(x):
        raise ValueError(f"{name} must be real")
    a = np.asarray(x, dtype=float)
    if ndim == 1 and a.ndim == 2 and a.shape[1] == 1:
        a = a[:, 0]
    if a.ndim != ndim or not np.isfinite(a).all():
        raise ValueError(f"{name} must be a finite {ndim}-dimensional array")
    return a


@dataclass
class ConstraintResult:
    rank: int
    null_dim: int
    particular: np.ndarray
    nullspace: np.ndarray
    residual: float
    matrix: np.ndarray
    target: np.ndarray
    rtol: float

    def check(self, coefficients):
        error = self.matrix @ coefficients - self.target
        scale = abs(self.matrix) @ abs(coefficients) + abs(self.target)
        # Allow for cancellation in zero rows of an otherwise nonzero solution.
        roundoff = 32 * np.finfo(float).eps * (
            np.linalg.norm(self.matrix, axis=1) * np.linalg.norm(coefficients)
        )
        if np.any(abs(error) > self.rtol * scale + roundoff):
            raise ValueError("inconsistent or unresolved affine constraints")
        return float(np.linalg.norm(error) / max(1.0, np.linalg.norm(self.target)))


class ConstraintCompiler:
    def compile(self, A: np.ndarray, d: np.ndarray, rtol: float = 1e-10) -> ConstraintResult:
        A = _array(A, "A", 2).copy()
        d = _array(d, "b", 1).copy()
        if A.shape[0] != d.size or not 0 < rtol < 1:
            raise ValueError("check constraint dimensions and tolerance")
        # Only wide systems require the full right singular basis.
        u, s, vh = np.linalg.svd(A, full_matrices=A.shape[0] < A.shape[1])
        rank = int(np.sum(s > s[0] * rtol)) if s.size else 0
        particular = vh[:rank].T @ ((u[:, :rank].T @ d) / s[:rank])
        nullspace = vh[rank:].T.copy()
        result = ConstraintResult(rank, nullspace.shape[1], particular, nullspace,
                                  0.0, A, d, rtol)
        result.residual = result.check(particular)
        return result

    def solve(self, X, y, result, threshold=0.0):
        return fit_sparse(X, y, threshold, result)[0]


def prescreen(expressions, cache: SharedExpressionCache):
    t0 = time.perf_counter()
    normalized = [cache.normalize(x) for x in expressions]
    keys = [json.dumps(x, sort_keys=True, separators=(",", ":"), ensure_ascii=False) for x in normalized]
    unique = list(dict.fromkeys(keys))
    return normalized, {"input": len(expressions), "unique": len(unique),
                        "removed": len(expressions) - len(unique),
                        "seconds": time.perf_counter() - t0}


def _fit(X, y, constraints):
    if constraints is None:
        return np.linalg.lstsq(X, y, rcond=None)[0]
    c = constraints.particular
    if not constraints.null_dim:
        return c.copy()
    K = constraints.nullspace
    return c + K @ np.linalg.lstsq(X @ K, y - X @ c, rcond=None)[0]


def fit_sparse(X, y, threshold=1e-8, constraints=None):
    """Fit an explicit equation and refit on the proposed sparse support."""
    t0 = time.perf_counter()
    X, y = _array(X, "X", 2), _array(y, "y", 1)
    if not min(X.shape) or X.shape[0] != y.size:
        raise ValueError("X and y must have the same nonzero sample count")
    if not np.isfinite(threshold) or threshold < 0:
        raise ValueError("threshold must be finite and nonnegative")
    if constraints is not None and X.shape[1] != constraints.matrix.shape[1]:
        raise ValueError("X and A must have the same number of columns")
    coef = _fit(X, y, constraints)
    keep = abs(coef) >= threshold * max(1.0, np.max(abs(coef)))
    if not keep.all():
        reduced = None
        if constraints is not None:
            try:
                reduced = ConstraintCompiler().compile(
                    constraints.matrix[:, keep], constraints.target, constraints.rtol
                )
            except ValueError:
                # The excluded terms are needed to satisfy the physical constraints.
                keep[:] = True
        if not keep.all():
            coef = np.zeros(X.shape[1])
            coef[keep] = _fit(X[:, keep], y, reduced)
    violation = None if constraints is None else constraints.check(coef)
    return coef, {"fit_seconds": time.perf_counter() - t0,
                  "residual": float(np.linalg.norm(X @ coef - y) / (np.linalg.norm(y) or 1.0)),
                  "constraint_residual": violation, "nonzero": int(np.count_nonzero(coef))}


def fit_implicit(X, constraints=None, rtol=1e-10):
    """Return the minimizing subspace for homogeneous equations, up to scale."""
    X = _array(X, "X", 2)
    if not min(X.shape) or not 0 < rtol < 1:
        raise ValueError("expected nonempty X and 0 < rtol < 1")
    if constraints is not None:
        if np.any(constraints.target) or constraints.matrix.shape[1] != X.shape[1]:
            raise ValueError("implicit equations require matching homogeneous constraints")
        if not constraints.null_dim:
            raise ValueError("only the zero vector satisfies the constraints")
        Z = X @ constraints.nullspace
    else:
        Z = X
    _, singular, vh = np.linalg.svd(Z, full_matrices=Z.shape[0] < Z.shape[1])
    spectrum = np.pad(singular, (0, Z.shape[1] - singular.size))
    basis = vh[spectrum <= spectrum[-1] + rtol * spectrum[0]]
    if constraints is not None:
        basis = basis @ constraints.nullspace.T
    # Fix an orientation for each unit vector without choosing among tied directions.
    signs = np.sign(basis[np.arange(len(basis)), np.argmax(abs(basis), axis=1)])
    basis = basis * signs[:, None]
    violation = None if constraints is None else max(map(constraints.check, basis))
    return basis, {"dimension": len(basis), "minimum_singular_value": float(spectrum[-1]),
                   "residual_norms": np.linalg.norm(X @ basis.T, axis=0).tolist(),
                   "constraint_residual": violation}
