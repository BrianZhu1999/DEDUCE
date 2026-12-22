"""Refit the clean flow structures to five noisy observations of flow C."""
import argparse
import json
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from discover import equations, grid, load_operators, relative_residual
from extrapolate import refit, structures

SEEDS = range(47001, 47006)
WINDOW = 729 * 5
MEASURED = ("rho", "u", "v", "w", "T")


def perturb(source, seed, destination):
    import h5py

    rng = np.random.Generator(np.random.PCG64(seed))
    with h5py.File(source) as f, h5py.File(destination, "x") as out:
        fields = {}
        for key in MEASURED:
            clean = f[key][:]
            if clean.shape != (61, 48, 48, 48) or clean.dtype != np.float64:
                raise ValueError(f"Expected 61 double-precision snapshots on the 48-cell grid: {key}")
            fields[key] = clean + 0.01 * clean.std() * rng.standard_normal(clean.shape)
        rho, u, v, w, temperature = (fields[k] for k in MEASURED)
        if np.min(rho) <= 0 or np.min(temperature) <= 0:
            raise ValueError("Non-positive measured density or temperature")
        fields["p"] = rho * f.attrs["R"] * temperature
        fields["E"] = fields["p"]/(f.attrs["gamma"]-1) + 0.5*rho*(u*u + v*v + w*w)
        for key in ("t", "x", "y", "z"):
            f.copy(key, out)
        for key, value in fields.items():
            out[key] = value


def windows(folder):
    arrays = {key: np.load(folder/f"{key}.npy", mmap_mode="r") for key in ("X", "y", "target")}
    for key in ("y", "target"):
        arrays[key] = arrays[key].ravel()
    if arrays["X"].shape != (3*WINDOW, 279) or any(len(a) != 3*WINDOW for a in arrays.values()):
        raise ValueError(f"Invalid observation windows: {folder}")
    return ({k: a[:WINDOW] for k, a in arrays.items()}, {k: a[-WINDOW:] for k, a in arrays.items()})


def select(training, validation, systems, operators, test):
    models = refit(systems, training, operators)
    rows = []
    for m in models:
        c = np.array([float(Fraction(v)) for v in m["theta_exact"]])
        rows.append(dict(id=m["id"], terms=m["expanded_nonzero"], nodes=m["complexity"][0],
                         free=m["free"], loss=relative_residual(validation, c)))
    floor = min(r["loss"] for r in rows)
    eligible = [r for r in rows if r["loss"] <= 1.1*floor]
    chosen = min(eligible, key=lambda r: (r["terms"], r["nodes"], r["free"], r["loss"], r["id"]))
    theta = models[chosen["id"]]["theta_exact"]
    coefficients = np.array([float(Fraction(v)) for v in theta])
    return dict(selected=chosen, minimum=floor, eligible=len(eligible), candidates=len(rows),
                transfer=relative_residual(test, coefficients),
                equations=equations(operators, theta)), coefficients


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--fields", type=Path, help="Directory containing c48/fields48.h5")
    src.add_argument("--grids", type=Path, help="Previously projected noisy grids")
    parser.add_argument("--analysis", type=Path, required=True)
    parser.add_argument("--operators", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    operators = load_operators(args.operators)
    systems = structures(args.analysis)
    test = grid(args.analysis/"grids", 48, "b")
    args.output.mkdir(parents=True, exist_ok=True)
    for i, seed in enumerate(SEEDS, 1):
        folder = (args.grids or args.output/"grids")/f"rep{i}"
        if args.fields:
            from projection import project
            folder.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=args.output) as scratch:
                file = Path(scratch)/"measurements.h5"
                perturb(args.fields/"c48"/"fields48.h5", seed, file)
                arrays = project(file, 48, operators, args.device)
                for key in ("X", "y", "target"):
                    np.save(folder/f"{key}.npy", arrays[key])
        result, c = select(*windows(folder), systems, operators, test)
        result["seed"] = seed
        (args.output/f"{seed}.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
        np.save(args.output/f"{seed}.npy", c)
        print(seed, result["selected"], result["transfer"], flush=True)


if __name__ == "__main__":
    main()
