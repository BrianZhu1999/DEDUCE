"""Run constrained sparse fitting on a prepared feature archive.

The archive must contain ``X`` and ``y`` arrays. Optional ``A`` and ``b``
arrays define the exact linear constraints on the complete equation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from deduce.discovery import ConstraintCompiler, fit_sparse


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=1e-8)
    args = parser.parse_args()
    with np.load(args.features) as archive:
        X = np.asarray(archive["X"], dtype=float)
        y = np.asarray(archive["y"], dtype=float)
        constraints = None
        if "A" in archive and "b" in archive:
            constraints = ConstraintCompiler().compile(archive["A"], archive["b"])
    coefficients, fit_record = fit_sparse(X, y, threshold=args.threshold, constraints=constraints)
    record = {
        "coefficients": coefficients.tolist(),
        "fit": fit_record,
        "constraint": None if constraints is None else {
            "rank": constraints.rank,
            "null_dim": constraints.null_dim,
            "residual": constraints.residual,
        },
        "feature_shape": list(X.shape),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
