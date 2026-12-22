"""Construct the matched second- and fourth-order designs from dust fields."""

import argparse
from pathlib import Path

import numpy as np

import metric_fourth
import metric_second


HERE = Path(__file__).resolve().parent


def assemble(path, grid, output, order="both"):
    # Use the same spacetime points and train/test split on every resolution.
    with np.load(HERE / "designs/second/n16.npz") as panel:
        meta = {k: panel[k] for k in ("time", "time16", "train", "idx16", "xyz")}
    for name, module in (("second", metric_second), ("fourth", metric_fourth)):
        if name != order and order != "both":
            continue
        if name == "fourth" and grid == 16:
            if order == "fourth":
                raise ValueError("Fourth derivatives require at least seven frames.")
            continue
        target = output / name / f"n{grid}.npz"
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            raise FileExistsError(target)
        X = module.design(path, meta, grid, HERE / "operators")
        if not np.isfinite(X).all():
            raise ValueError("Non-finite tensor component.")
        with target.open("xb") as fp:
            np.savez_compressed(fp, X=X, **meta)
        print(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fields", type=Path, required=True)
    parser.add_argument("--grid", type=int, choices=(16, 32, 64, 128), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--order", choices=("second", "fourth", "both"), default="both")
    args = parser.parse_args()
    assemble(args.fields, args.grid, args.output, args.order)
