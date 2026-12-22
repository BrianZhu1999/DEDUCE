"""Select dust field equations across matched grids and held-out spacetime points."""

import argparse
import json
from pathlib import Path

import fourth
import second


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=Path(__file__).resolve().parent / "designs")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--order", choices=("second", "fourth", "both"), default="both")
    args = parser.parse_args()
    for order, solver in (("second", second), ("fourth", fourth)):
        if args.order not in ("both", order):
            continue
        dest = args.output / order
        survivors = solver.run(args.inputs / order, dest)
        terms = ("G", "g", "-T", "g*tau") if order == "second" else fourth.COLUMNS
        models = {
            mask: [term for j, term in enumerate(terms) if mask & (1 << j)] for mask in survivors
        }
        result = json.dumps(models, indent=2)
        (dest / "models.json").write_text(result + "\n", encoding="utf-8")
        print(order, result)


if __name__ == "__main__":
    main()
