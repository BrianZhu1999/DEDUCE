"""Fit sparse regression models to the common constrained flow operators."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy import linalg
from sklearn.linear_model import Lasso, OrthogonalMatchingPursuit
import pysindy as ps

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cases" / "compressible_flow"))
from discover import GRIDS, equations, expansion, grid, load_operators, relative_residual


def threshold_ridge(X, y, threshold, ridge, iterations):
    """Sequentially threshold ridge fits, then debias the retained coefficients."""
    def solve(z):
        gram = z.T @ z + ridge * np.eye(z.shape[1])
        return np.linalg.lstsq(gram, z.T @ y, rcond=None)[0]

    c = solve(X)
    selected = np.flatnonzero(np.abs(c) > threshold)
    size = len(c)
    for step in range(iterations):
        keep = np.flatnonzero(np.abs(c) >= threshold)
        if len(keep) == size:
            break
        if not len(keep):
            if step == 0:
                return c
            break
        selected = keep
        size = len(keep)
        c.fill(0)
        c[keep] = solve(X[:, keep])
    if len(selected):
        c[selected] = np.linalg.lstsq(X[:, selected], y, rcond=None)[0]
    return c


def regress(method, h, options, X, y):
    if method in ("SR3", "STLSQ"):
        settings = dict(threshold=h, max_iter=options["iterations"])
        if method == "STLSQ":
            model = ps.STLSQ(alpha=options["ridge"], **settings)
        else:
            model = ps.SR3(nu=options["nu"], thresholder=options["thresholder"], **settings)
        return model.fit(X, y).coef_.ravel()
    scales = np.linalg.norm(X, axis=0)
    scales[scales == 0] = 1
    z = X / scales
    norm = np.linalg.norm(y)
    b = y / norm
    if method == "OMP":
        c = OrthogonalMatchingPursuit(n_nonzero_coefs=int(h), fit_intercept=False,
                                     precompute=True).fit(z, b).coef_
    elif method == "LASSO":
        alpha = h * np.max(np.abs(z.T @ b)) / len(z)
        c = Lasso(alpha=alpha, fit_intercept=False, tol=1e-6, max_iter=20000,
                  precompute=True).fit(z, b).coef_
    elif method == "PDE-FIND":
        c = threshold_ridge(z, b, h, options["ridge"], options["iterations"])
    else:
        raise ValueError(f"Unknown method: {method}")
    return c * norm / scales


def run(grids, output):
    config = json.loads(Path(__file__).with_name("compressible_flow_protocol.json").read_text())
    operators = load_operators()
    expanded = expansion(operators)
    train = [grid(grids, n, "a") for n in GRIDS]
    X, y = [np.concatenate([block[k] for block in train]) for k in ("X", "y")]
    # Thin QR of the augmented matrix preserves the full training loss.
    upper = linalg.qr(np.column_stack((X, y)), mode="r", overwrite_a=True)[0][:X.shape[1]+1]
    X, y = np.ascontiguousarray(upper[:, :-1]), np.ascontiguousarray(upper[:, -1])
    coarse, fine = (grid(grids, n, "b") for n in (48, 96))
    selected, results = {}, {}
    for method, options in config["methods"].items():
        rows, fits = [], {}
        parameter = {"OMP": "support", "LASSO": "alpha_scale"}.get(method, "threshold")
        for h in options[parameter]:
            c = regress(method, h, options, X, y)
            if not np.isfinite(c).all():
                raise ArithmeticError(f"Non-finite fit: {method}, {h}")
            residual = fine["X"] @ c - fine["y"]
            mid = coarse["X"] @ c - coarse["y"]
            rows.append(dict(parameter=h, loss=float(np.linalg.norm(residual)),
                             shift=float(np.linalg.norm(residual-mid)),
                             terms=int(np.count_nonzero(expanded @ np.r_[1, c]))))
            fits[h] = c
        best = min(rows, key=lambda r: r["loss"])
        for r in rows:
            r["eligible"] = r["loss"] - r["shift"] <= best["loss"] + best["shift"]
        chosen = min((r for r in rows if r["eligible"]),
                     key=lambda r: (r["terms"], r["loss"], r["parameter"]))
        selected[method] = fits[chosen["parameter"]]
        results[method] = dict(selected=chosen, candidates=rows)

    output.mkdir(parents=True, exist_ok=True)
    np.savez(output/"coefficients.npz", **selected)
    for method, c in selected.items():
        results[method]["transfer"] = {
            str(n): relative_residual(grid(grids, n, "c"), c) for n in GRIDS
        }
        (output/f"{method}.json").write_text(json.dumps(equations(operators, c), allow_nan=False))
    (output/"comparison.json").write_text(json.dumps(results, indent=2, allow_nan=False)+"\n")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.analysis/"grids", args.output)
