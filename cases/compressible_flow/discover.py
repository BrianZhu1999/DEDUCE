"""Select a coupled flow equation on two independent validation grids."""
import argparse
import csv
from fractions import Fraction
import gzip
import json
from pathlib import Path

import numpy as np
from scipy import sparse

from search import P, TrainingSearch

GRIDS = (24, 48, 96)
OUTPUTS = ("rho", "rho_u", "rho_v", "rho_w", "E")


def load_operators(path=None):
    with gzip.open(path or Path(__file__).with_name("operators.json.gz"), "rt") as stream:
        operators = json.load(stream)
    if len(operators["expanded_rows"]) != len(operators["expanded_exact"]):
        raise ValueError("Inconsistent operator expansion")
    return operators


def grid(folder, n, flow):
    path = folder / f"{n}{flow}"
    block = {k: np.load(path / f"{k}.npy", mmap_mode="r") for k in ("X", "y", "target")}
    for key in ("y", "target"):
        block[key] = block[key].ravel()
    if block["X"].shape != (10935, P) or any(block[k].size != 10935 for k in ("y","target")):
        raise ValueError(f"Invalid weak grid: {path}")
    if any(not np.isfinite(v).all() for v in block.values()) or not np.linalg.norm(block["target"]):
        raise ValueError(f"Invalid observations: {path}")
    return block


def expansion(operators):
    ii, jj, xx = zip(*[(i, j, a / b) for i, row in enumerate(operators["expanded_exact"])
                      for j, a, b in row])
    return sparse.csr_matrix((xx, (ii, jj)), shape=(len(operators["expanded_rows"]), P+1))


def equations(operators, coefficients):
    """Apply the rational expansion before rounding, preserving structural zeros."""
    theta = [Fraction(1), *map(Fraction, coefficients)]
    labels = [field + ("_" + "".join("xyz"[j] for j in axes) if axes else "")
              for field, axes in operators["jet_labels"]]
    rhs = {eq: {} for eq in OUTPUTS}
    for (eq, monomial), row in zip(operators["expanded_rows"], operators["expanded_exact"], strict=True):
        value = sum(Fraction(a, b)*theta[j] for j, a, b in row)
        if value:
            term = "*".join(labels[m] for m in monomial)
            rhs[OUTPUTS[eq]][term] = float(value)
    return rhs


def relative_residual(block, coefficients):
    return float(np.linalg.norm(block["X"] @ coefficients - block["y"]) /
                 np.linalg.norm(block["target"]))


def rank_models(models, coarse, fine):
    rows = []
    for start in range(0, len(models), 32):
        group = models[start:start+32]
        theta = np.array([[float(Fraction(v)) for v in m["theta_exact"]] for m in group]).T
        previous = coarse["X"] @ theta - coarse["y"][:, None]
        residual = fine["X"] @ theta - fine["y"][:, None]
        losses = np.linalg.norm(residual, axis=0)
        shifts = np.linalg.norm(residual-previous, axis=0)
        for m, loss, shift in zip(group, losses, shifts, strict=True):
            rows.append(dict(id=m["id"], terms=m["expanded_nonzero"], nodes=m["complexity"][0],
                             free=m["free"], loss=float(loss), shift=float(shift)))
    best = min(rows, key=lambda r: (r["loss"], r["id"]))
    for r in rows:
        r["eligible"] = r["loss"]-r["shift"] <= best["loss"]+best["shift"]
    selected = min((r for r in rows if r["eligible"]),
                   key=lambda r: (r["terms"], r["nodes"], r["free"], r["loss"], r["id"]))
    return rows, selected, best


def fit(grids, output, operators):
    train = grid(grids, 48, "a")
    search = TrainingSearch(operators, train["X"], train["y"])
    models = search.train()
    rows, chosen, minimum = rank_models(models, grid(grids, 48, "b"), grid(grids, 96, "b"))
    model = models[chosen["id"]]
    rhs = equations(operators, model["theta_exact"])
    if sum(map(len, rhs.values())) != chosen["terms"]:
        raise ArithmeticError("Expanded support does not match the selected structure")
    coefficients = np.array([float(Fraction(x)) for x in model["theta_exact"]])
    transfer = {str(n): relative_residual(grid(grids, n, "c"), coefficients) for n in GRIDS}
    result = dict(candidates=len(rows), eligible=sum(r["eligible"] for r in rows),
                  minimum=minimum, selected=chosen, transfer=transfer, equations=rhs)
    output.mkdir(parents=True, exist_ok=True)
    with gzip.open(output/"structures.json.gz", "wt") as stream:
        json.dump(list(search.ids), stream, separators=(",", ":"))
    with (output/"candidates.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output/"selected.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    np.save(output/"coefficients.npy", coefficients)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--fields", type=Path, help="Flow folders a24 through c96")
    src.add_argument("--grids", type=Path, help="Previously projected grids")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--operators", type=Path, help="Compiled operator basis")
    args = parser.parse_args()
    operators = load_operators(args.operators)
    grids = args.grids
    if args.fields:
        from projection import project
        grids = args.output/"grids"
        for flow in "abc":
            for n in GRIDS:
                file = args.fields / f"{flow}{n}" / f"fields{n}.h5"
                print(f"Projecting {file}", flush=True)
                arrays = project(file, n, operators, args.device)
                folder = grids/f"{n}{flow}"
                folder.mkdir(parents=True, exist_ok=True)
                for key, value in arrays.items():
                    np.save(folder/f"{key}.npy", value)
    result = fit(grids, args.output, operators)
    print(json.dumps({k: v for k, v in result.items() if k != "equations"}, indent=2))


if __name__ == "__main__":
    main()
