"""Generate a matched set of flow simulations on three grids."""

import argparse
from pathlib import Path

from run_jaxfluids import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path)
    parser.add_argument("--numerical", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--grid", type=int, choices=(24, 48, 96))
    parser.add_argument("--trajectory", choices=("a", "b", "c"), default="a")
    parser.add_argument("--all", action="store_true", help="Run the nine flow/grid combinations")
    args = parser.parse_args()
    if args.all:
        if args.case or args.numerical or args.grid:
            parser.error("--all uses the case and numerical settings in configs/")
        configs = Path(__file__).resolve().parent / "configs"
        for flow in "abc":
            for n in (24, 48, 96):
                case = "trajectory_b/case48.json" if flow == "b" else f"case{n}_{flow}.json"
                numerical = {"a": "numerical.json", "b": "trajectory_b/numerical.json",
                             "c": "numerical_c.json"}[flow]
                run(configs/case, configs/numerical, args.output/f"{flow}{n}", n, flow)
    elif args.case and args.numerical and args.grid:
        run(args.case, args.numerical, args.output, args.grid, args.trajectory)
    else:
        parser.error("Choose --all or specify --case, --numerical and --grid")


if __name__ == "__main__":
    main()
