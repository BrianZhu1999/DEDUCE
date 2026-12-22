"""Evolve a periodic dust cosmology from constraint-corrected initial data."""

import argparse
from pathlib import Path

from assemble import assemble
import initial
from run_einstein_toolkit import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed-executable", type=Path, required=True)
    parser.add_argument("--evolution-executable", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--launcher", default="mpirun")
    parser.add_argument(
        "--grid", type=int, choices=(16, 32, 64, 128), nargs="+", default=(16, 32, 64, 128)
    )
    args = parser.parse_args()
    seed = args.seed_executable.resolve(strict=True)
    evolution = args.evolution_executable.resolve(strict=True)
    if seed.samefile(evolution):
        parser.error("Use distinct binaries for the analytic seed and corrected dust evolution.")
    for n in args.grid:
        grid_dir = args.output / f"n{n}"
        grid_dir.mkdir(parents=True, exist_ok=False)
        fields = run(seed, n, grid_dir / "seed", launcher=args.launcher)
        initial.solve(fields, grid_dir / "initial")
        corrected = grid_dir / "initial" / "corrected.npz"
        result = run(
            evolution, n, grid_dir / "evolution", corrected=corrected, launcher=args.launcher
        )
        initial.verify_import(corrected, result)
        assemble(result, n, args.output / "designs")


if __name__ == "__main__":
    main()
