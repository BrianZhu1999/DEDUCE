"""Run constrained sparse fitting on a prepared feature archive.

Explicit fits use X and y. Homogeneous fits use X and --implicit.
Supply A and b together to constrain the coefficients.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from deduce.discovery import ConstraintCompiler, fit_implicit, fit_sparse


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threshold", type=float, help="relative cutoff for explicit fits")
    parser.add_argument("--implicit", action="store_true", help="find unit-norm homogeneous relations")
    args = parser.parse_args()
    with np.load(args.features) as archive:
        X = archive["X"]
        if ("A" in archive) != ("b" in archive):
            parser.error("supply both A and b")
        constraints = None
        if "A" in archive and "b" in archive:
            constraints = ConstraintCompiler().compile(archive["A"], archive["b"])
        if args.implicit:
            if args.threshold is not None or ("y" in archive and np.any(archive["y"])):
                parser.error("--implicit requires homogeneous data and no threshold")
            coefficients, fit_record = fit_implicit(X, constraints)
        else:
            if "y" not in archive:
                parser.error("explicit fits require y; use --implicit for homogeneous equations")
            coefficients, fit_record = fit_sparse(
                X, archive["y"], 1e-8 if args.threshold is None else args.threshold, constraints
            )
    record = {
        ("basis" if args.implicit else "coefficients"): coefficients.tolist(),
        "fit": fit_record,
        "constraint": None if constraints is None else {
            "rank": constraints.rank,
            "null_dim": constraints.null_dim,
            "residual": fit_record["constraint_residual"],
        },
        "feature_shape": list(X.shape),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
