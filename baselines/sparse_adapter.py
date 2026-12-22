"""Small, dependency-light sparse adapters for the published transport schema.

The adapter consumes an observation archive with ``x``, ``t`` and ``u`` arrays
and returns a machine-readable equation record.  The feature library is the
transport library ``[u_x, u_xx]``; the protocol file controls the estimator
grid.  No reference equation or result archive is read by this module.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


def _spectral_derivative(values: np.ndarray, x: np.ndarray, order: int) -> np.ndarray:
    """Differentiate the periodic spatial axis of a time-by-space field."""
    dx = float(x[1] - x[0])
    wave = 2j * np.pi * np.fft.fftfreq(x.size, d=dx)
    shape = (1, x.size)
    return np.fft.ifft(np.fft.fft(values, axis=1) * wave.reshape(shape) ** order, axis=1).real


def _features(observations: Path) -> tuple[np.ndarray, np.ndarray, list[str], list[np.ndarray]]:
    with np.load(observations) as data:
        required = {"x", "t", "u"}
        missing = required.difference(data.files)
        if missing:
            raise ValueError(f"observation archive is missing: {sorted(missing)}")
        x = np.asarray(data["x"], dtype=float)
        t = np.asarray(data["t"], dtype=float)
        u = np.asarray(data["u"], dtype=float)

    if u.shape != (t.size, x.size):
        raise ValueError(f"u must have shape (len(t), len(x)); received {u.shape}")
    if t.size < 3 or x.size < 4:
        raise ValueError("at least three time samples and four spatial samples are required")

    dt = float(t[1] - t[0])
    target = np.gradient(u, dt, axis=0, edge_order=2).ravel()
    ux = _spectral_derivative(u, x, 1).ravel()
    uxx = _spectral_derivative(u, x, 2).ravel()
    return np.column_stack([ux, uxx]), target, ["u_x", "u_xx"], [ux, uxx]


def _standardize(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    scales = np.linalg.norm(X, axis=0)
    scales[scales == 0] = 1.0
    y_scale = max(float(np.linalg.norm(y)), 1.0)
    return X / scales, y / y_scale, scales, y_scale


def _ridge(X: np.ndarray, y: np.ndarray, alpha: float) -> np.ndarray:
    gram = X.T @ X + alpha * np.eye(X.shape[1])
    return np.linalg.solve(gram, X.T @ y)


def _stlsq(X: np.ndarray, y: np.ndarray, threshold: float, alpha: float, iterations: int) -> np.ndarray:
    coef = _ridge(X, y, alpha)
    for _ in range(iterations):
        keep = np.abs(coef) >= threshold
        if not np.any(keep):
            return np.zeros_like(coef)
        updated = np.zeros_like(coef)
        updated[keep] = _ridge(X[:, keep], y, alpha)
        if np.allclose(updated, coef, rtol=0.0, atol=1e-12):
            return updated
        coef = updated
    return coef


def _omp(X: np.ndarray, y: np.ndarray, support_budget: int) -> np.ndarray:
    residual = y.copy()
    support: list[int] = []
    for _ in range(min(support_budget, X.shape[1])):
        scores = np.abs(X.T @ residual)
        scores[support] = -np.inf
        index = int(np.argmax(scores))
        if not np.isfinite(scores[index]) or scores[index] <= 1e-14:
            break
        support.append(index)
        coef_support = np.linalg.lstsq(X[:, support], y, rcond=None)[0]
        residual = y - X[:, support] @ coef_support
    coef = np.zeros(X.shape[1], dtype=float)
    if support:
        coef[support] = np.linalg.lstsq(X[:, support], y, rcond=None)[0]
    return coef


def _lasso(X: np.ndarray, y: np.ndarray, alpha: float, iterations: int = 5000) -> np.ndarray:
    """Coordinate-descent LASSO with a deterministic stopping rule."""
    coef = np.zeros(X.shape[1], dtype=float)
    column_norm = np.sum(X * X, axis=0)
    for _ in range(iterations):
        previous = coef.copy()
        for j in range(X.shape[1]):
            if column_norm[j] == 0:
                continue
            residual = y - X @ coef + X[:, j] * coef[j]
            rho = float(X[:, j] @ residual)
            shrink = max(abs(rho) - alpha, 0.0)
            coef[j] = np.sign(rho) * shrink / column_norm[j]
        if np.max(np.abs(coef - previous)) < 1e-10:
            break
    return coef


def fit(observations: Path, method: str, protocol: dict[str, Any]) -> dict[str, Any]:
    X, y, names, _ = _features(observations)
    Xn, yn, scales, y_scale = _standardize(X, y)
    settings = protocol["methods"].get(method)
    if settings is None:
        raise ValueError(f"method {method!r} is not registered in the protocol")

    if method in {"PDE-FIND", "STLSQ"}:
        candidates = [
            _stlsq(Xn, yn, float(threshold), float(alpha), int(settings["iterations"]))
            for alpha in settings["ridge"]
            for threshold in settings["threshold"]
        ]
    elif method == "OMP":
        candidates = [_omp(Xn, yn, int(k)) for k in settings["support"]]
    elif method == "LASSO":
        candidates = [_lasso(Xn, yn, float(alpha), int(settings["iterations"])) for alpha in settings["alpha"]]
    else:
        raise ValueError(f"unsupported estimator {method!r}")

    def objective(coef: np.ndarray) -> tuple[float, int]:
        residual = float(np.linalg.norm(Xn @ coef - yn) / max(np.linalg.norm(yn), 1.0))
        return residual + 1e-6 * int(np.count_nonzero(coef)), int(np.count_nonzero(coef))

    selected = min(candidates, key=objective)
    coefficients = selected * y_scale / scales
    residual = float(np.linalg.norm(X @ coefficients - y) / max(np.linalg.norm(y), 1.0))
    return {
        "method": method,
        "terms": [{"name": name, "coefficient": float(value)} for name, value in zip(names, coefficients)],
        "relative_residual": residual,
        "n_observations": int(y.size),
        "protocol": settings,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit a transport baseline on an observation archive")
    parser.add_argument("--method", choices=["PDE-FIND", "OMP", "LASSO", "STLSQ"], required=True)
    parser.add_argument("--observations", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("transport_protocol.json"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    protocol = json.loads(args.config.read_text(encoding="utf-8"))
    record = fit(args.observations, args.method, protocol)
    payload = json.dumps(record, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    else:
        print(payload, end="")


if __name__ == "__main__":
    main()
