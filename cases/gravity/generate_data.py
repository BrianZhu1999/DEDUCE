"""Dispatch the published Einstein Toolkit parameter-file workflow."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from run_einstein_toolkit import run


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--executable", type=Path, required=True)
    parser.add_argument("--parameter-file", type=Path, required=True,
                        help="cases/gravity/configs/initial.par or dust.par")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mpi", type=int, default=1)
    parser.add_argument("--launcher", default="mpirun")
    parser.add_argument("--cactus-level", type=int, default=3)
    args = parser.parse_args()
    print(run(args.executable, args.parameter_file, args.output,
              mpi=args.mpi, launcher=args.launcher,
              cactus_level=args.cactus_level))


if __name__ == "__main__":
    main()
