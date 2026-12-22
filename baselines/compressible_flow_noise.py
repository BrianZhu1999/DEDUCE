"""Compare five regression methods on the same noisy time windows of flow C."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy import linalg

from compressible_flow import grid, regress, relative_residual, load_operators, equations
from noise import SEEDS, windows


def compare(training, validation, tests, options):
    X, y = training["X"], training["y"]
    upper = linalg.qr(np.column_stack((X, y)), mode="r", overwrite_a=True)[0][:X.shape[1]+1]
    compressed = np.ascontiguousarray(upper[:, :-1]), np.ascontiguousarray(upper[:, -1])
    chosen, results = {}, {}
    for method, settings in options.items():
        parameter = {"OMP": "support", "LASSO": "alpha_scale"}.get(method, "threshold")
        design = (X, y) if method in ("SR3", "STLSQ") else compressed
        fits, rows = {}, []
        for value in settings[parameter]:
            c = regress(method, value, settings, *design)
            if not np.isfinite(c).all():
                raise ArithmeticError(f"Non-finite fit: {method}, {value}")
            rows.append(dict(parameter=value, loss=relative_residual(validation, c),
                             active=int(np.count_nonzero(c))))
            fits[value] = c
        best = min(rows, key=lambda r: (r["loss"], r["active"], r["parameter"]))
        chosen[method] = fits[best["parameter"]]
        transfer = {k: relative_residual(test, chosen[method]) for k, test in tests.items()}
        results[method] = dict(selected=best, candidates=rows, transfer=transfer)
    return results, chosen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis", type=Path, required=True)
    parser.add_argument("--grids", type=Path, required=True, help="Noisy grids with folders rep1 to rep5")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(Path(__file__).with_name("compressible_flow_protocol.json").read_text())
    operators = load_operators()
    tests = {flow: grid(args.analysis/"grids", 48, flow) for flow in "bc"}
    args.output.mkdir(parents=True, exist_ok=True)
    for i, seed in enumerate(SEEDS, 1):
        results, selected = compare(*windows(args.grids/f"rep{i}"), tests, config["methods"])
        np.savez(args.output/f"{seed}.npz", **selected)
        for method, c in selected.items():
            results[method]["equations"] = equations(operators, c)
        (args.output/f"{seed}.json").write_text(json.dumps(results, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
