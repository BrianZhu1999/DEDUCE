"""Scalar inputs for the external method adapters."""

import hashlib
import json
import math
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from transport_native import (
    monomials,
    multiindices,
    deriv_ast,
    derivative,
    target_values,
    score,
    admissible_columns,
    terms,
    observed_expression,
)


def inputs(args):
    meta = json.loads((args.data / "metadata.json").read_text(encoding="utf-8"))
    case = next((r for r in meta["conditions"] if r["id"] == args.case), None)
    if case is None:
        raise ValueError("Unknown condition: " + args.case)
    coef = "a" if "a" in meta["fields"] else "v"
    path = args.data / args.case / "observations.npz"
    with np.load(path, allow_pickle=False) as f:
        values = {k: f[k] for k in ("x", "t", "u", coef)}
    coord = {"t": values["t"], "x": values["x"]}
    groups = {
        name: case.get(name + "_groups", meta.get(name + "_groups")) for name in ("train", "validation")
    }
    if sorted(groups["train"] + groups["validation"]) != list(range(len(values["u"]))):
        raise ValueError("The fitting and validation groups must partition the trajectories.")
    blocks = {
        name: [
            {"fields": {"u": values["u"][i], coef: values[coef][i]}, "coords": coord, "trajectory": i}
            for i in indices
        ]
        for name, indices in groups.items()
    }
    schema = {
        "fields": [{"name": "u", "role": "state"}, {"name": coef, "role": "observed_coefficient"}],
        "spatial_axes": ["x"],
        "targets": [{"field": "u", "time_order": 1}],
        "boundary": {"x": "periodic"},
    }
    return schema, ["u", coef], blocks, sha(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for x in iter(lambda: f.read(1 << 20), b""):
            h.update(x)
    return h.hexdigest()


def clean_json(v):
    if isinstance(v, dict):
        return {k: clean_json(x) for k, x in v.items()}
    if isinstance(v, (tuple, list)):
        return [clean_json(x) for x in v]
    if isinstance(v, np.ndarray):
        return clean_json(v.tolist())
    if isinstance(v, np.generic):
        return clean_json(v.item())
    if isinstance(v, float) and not math.isfinite(v):
        return None
    return v


def save(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(clean_json(obj), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
