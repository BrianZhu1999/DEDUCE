"""Run the published JAX-Fluids compressible-flow protocol."""

from __future__ import annotations

import argparse
from pathlib import Path

from run_jaxfluids import run


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", type=Path, required=True)
    parser.add_argument("--numerical", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--grid", type=int, choices=(24, 48, 96), required=True)
    parser.add_argument("--trajectory", choices=("a", "b", "c"), default="a")
    args = parser.parse_args()
    print(run(args.case, args.numerical, args.output, args.grid, args.trajectory))


if __name__ == "__main__":
    main()
