"""Identify a scalar balance from an observation archive."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from recursive import affine, runner
from recursive.contract_runtime import PhysicsContractCompiler
from recursive.fields import Block


def physical_constraints(coefficient):
    conservation = {"name": "conservation", "axis": "x"}
    reflection = {"name": "mirror_symmetry", "axis": "x", "field_parity": {"u": 1, coefficient: -1}}
    if coefficient == "v":
        conservation["conserved_field"] = "u"
        return [
            conservation,
            reflection,
            {"name": "galilean_invariance", "axis": "x", "velocity_field": "v"},
        ]
    reflection["target_parity"] = 1
    return [
        conservation,
        {"name": "zero_state_preserving", "state_fields": ["u"], "target_fields": ["u"]},
        reflection,
    ]


def identify(
    source, condition, train, validation, output, coefficient, seed=0, unconstrained=False, trial=False
):
    if set(train) & set(validation) or not train or not validation:
        raise ValueError("Fitting and validation trajectories must be distinct.")
    if not trial:
        if coefficient == "v":
            affine.install_memoization()
        affine.install()
    args = runner.build_parser().parse_args(["--case", condition])
    args.device = "cpu"
    args.root = str(output)
    args.run_id = condition
    args.variant = "clean_core"
    args.budgeted_selection = True
    args.layers, args.weak_rows, args.kmax = 3, 64, 2
    args.budget, args.closure_budget, args.beam, args.max_terms = 64, 64, 16, 4
    args.final_reserve = 0.2
    args.operator_prior = "polynomial_differential"
    args.save_full_features = True
    args.rank_partial = coefficient == "a"
    args.seconds = 59.8
    if coefficient == "v":
        args.seed = 1212040 + seed
        args.swap_rounds, args.swap_beam = 1, 4
    if not unconstrained:
        args.physics_contract = PhysicsContractCompiler().prepare_for_search(
            physical_constraints(coefficient)
        )

    splits = {"train": train, "validation": validation}
    meta = {
        "fields": [
            {"name": "u", "units": [0, 0, 0], "role": "state"},
            {"name": coefficient, "units": [0, 0, 0], "role": "known"},
        ],
        "spatial_axes": ["x"],
        "boundary": {"x": "periodic"},
        "splits": splits,
        "targets": [{"field": "u", "time_order": 1}],
        "parameters": {},
        "grammar_max_order": 2,
        "grammar_max_nodes": 9,
        "data_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "trajectory_group_ids": {str(i): f"{condition}:group{i}" for i in train + validation},
    }
    blocks = []
    with np.load(source, allow_pickle=False) as archive:
        state, velocity = archive["u"], archive[coefficient]
        coords = {k: archive[k] for k in ("t", "x")}
    if sorted(train + validation) != list(range(len(state))):
        raise ValueError("Each trajectory must belong to one split.")
    for name, indices in splits.items():
        for index in indices:
            fields = {"u": state[index], coefficient: velocity[index], "1": np.ones_like(state[index])}
            block = Block(
                fields,
                coords,
                ["x"],
                meta["boundary"],
                args.device,
                name,
                kmax=args.kmax,
                weak_rows=args.weak_rows,
                weak_row_seed=0,
            )
            block.independent_group_id = meta["trajectory_group_ids"][str(index)]
            block.observation_metadata = meta
            block.parameters = {}
            blocks.append(block)
    result = runner.execute_search(args, loaded=(meta, blocks, []))
    return result["selected"][0]


def main(coefficient="v"):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--condition", required=True)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--unconstrained", action="store_true")
    args = p.parse_args()
    meta = json.loads((args.data / "metadata.json").read_text(encoding="utf-8"))
    conditions = {x["id"]: x for x in meta["conditions"]}
    if not args.condition.replace("_", "").isalnum() or args.condition not in conditions:
        p.error("Choose a condition from " + ", ".join(conditions))
    row = conditions[args.condition]
    selected = identify(
        args.data / args.condition / "observations.npz",
        args.condition,
        row.get("train_groups") or meta["train_groups"],
        row.get("validation_groups") or meta["validation_groups"],
        args.output / args.condition,
        coefficient,
        row.get("replicate", 0),
        args.unconstrained,
    )
    print(json.dumps(selected["terms"], indent=2))


if __name__ == "__main__":
    main()
