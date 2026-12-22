"""Single-speed trial with a fixed candidate pool or open recursive discovery."""

import argparse
import json
from pathlib import Path

from discover import identify
import numpy as np
from scipy.integrate import trapezoid

from deduce.transport import observations
from recursive.contract_runtime import PhysicsContractCompiler
from recursive.expressions import unpack
from recursive.physics import fit_constrained_lstsq, select_candidate


EXPRESSIONS = {
    "u": ["u"],
    "ux": ["Dx", ["u"]],
    "uxx": ["Dxx", ["u"]],
    "flux": ["Dx", ["Mul", ["v"], ["u"]]],
    "uxxxx": ["Dxxxx", ["u"]],
}
SUPPORTS = [
    ("u",),
    ("ux",),
    ("uxx",),
    ("flux",),
    ("ux", "uxx"),
    ("flux", "uxx"),
    ("ux", "uxx", "u"),
    ("flux", "uxx", "u"),
    ("ux", "uxx", "uxxxx"),
    ("flux", "uxx", "uxxxx"),
]
CONTRACT = {
    "constraints": [
        {"name": "conservation", "axis": "x", "conserved_field": "u"},
        {"name": "mirror_symmetry", "axis": "x", "field_parity": {"u": 1, "v": -1}},
        {"name": "galilean_invariance", "axis": "x", "velocity_field": "v"},
    ]
}


def weak_rows(observed, speed, times):
    """Differentiate spatial test modes; integrate the time derivative by parts."""
    n = observed.shape[-1]
    wavenumbers = np.fft.fftfreq(n, d=1 / n)
    spectrum = np.fft.fft(observed, axis=1)
    spectrum[:, np.abs(wavenumbers) > 5] = 0
    derivatives = {
        order: np.fft.ifft(spectrum * (1j * wavenumbers) ** order, axis=1).real for order in (0, 1, 2, 4)
    }
    half = 12
    centers = range(half, len(times) - half, 12)
    table, target = [], []
    for center in centers:
        take = slice(center - half, center + half + 1)
        local = times[take]
        radius = local[-1] - times[center]
        z = (local - times[center]) / radius
        phi = (1 - z**2) ** 3
        dphi = -6 * z * (1 - z**2) ** 2 / radius
        projected = {
            order: trapezoid(values[take] * phi[:, None], local, axis=0)
            for order, values in derivatives.items()
        }
        table.append(
            np.column_stack(
                (projected[0], projected[1], projected[2], speed * projected[1], projected[4])
            )
        )
        target.append(-trapezoid(derivatives[0][take] * dphi[:, None], local, axis=0))
    return np.concatenate(table), np.concatenate(target)


def node_count(expression):
    return 1 + sum(node_count(child) for child in expression[1:])


def fit_candidates(train, ytrain, validation, yvalidation, mode):
    compiler = PhysicsContractCompiler()
    columns = list(EXPRESSIONS)
    denominator = max(float(np.mean(np.concatenate(yvalidation) ** 2)), 1e-30)
    candidates, rejected = [], []
    for support in SUPPORTS:
        ids = [columns.index(name) for name in support]
        expressions = [unpack(EXPRESSIONS[name]) for name in support]
        x = train[:, ids]
        if mode != "free":
            constraint = compiler.compile(
                CONTRACT, expressions=expressions, target_field="u", target_time_order=1
            )
            if not constraint["feasible"]:
                rejected.append({"support": list(support), "reason": "infeasible_physical_coefficients"})
                continue
            coefficients, rank, singular_values = fit_constrained_lstsq(
                x,
                ytrain,
                constraint["matrix"],
                np.asarray(constraint["rhs"]) * (-1 if mode == "reversed" else 1),
            )
        else:
            coefficients, _, rank, singular_values = np.linalg.lstsq(x, ytrain, rcond=1e-12)
        if rank != len(ids):
            raise ValueError(f"rank-deficient regression: {support}, rank={rank}")
        losses = [
            float(np.mean((matrix[:, ids] @ coefficients - target) ** 2) / denominator)
            for matrix, target in zip(validation, yvalidation)
        ]
        complexity = sum(node_count(EXPRESSIONS[name]) for name in support)
        candidates.append(
            {
                "name": "+".join(support),
                "support": list(support),
                "complexity": complexity,
                "training_relative_mse": float(
                    np.mean((x @ coefficients - ytrain) ** 2) / max(float(np.mean(ytrain**2)), 1e-30)
                ),
                "validation_relative_mse": float(np.mean(losses)),
                "validation_group_losses": losses,
                "score": float(np.mean(losses) + 1e-8 * complexity),
                "terms": [
                    {
                        "expression": EXPRESSIONS[name],
                        "text": expression.text(),
                        "coefficient": float(coefficient),
                    }
                    for name, expression, coefficient in zip(support, expressions, coefficients)
                ],
            }
        )
    return candidates, rejected


def fixed_pool(arrays, meta):
    rows = [
        weak_rows(values, float(velocity[0, 0]), arrays["t"])
        for values, velocity in zip(arrays["u"], arrays["v"], strict=True)
    ]
    n = len(meta["train_groups"])
    train, ytrain = [np.concatenate(items) for items in zip(*rows[:n])]
    validation, yvalidation = zip(*rows[n:])
    results = {}
    for mode in ("free", "constrained", "reversed"):
        candidates, rejected = fit_candidates(train, ytrain, validation, yvalidation, mode)
        selected, _, _ = select_candidate(
            candidates, CONTRACT if mode == "constrained" else None, target_field="u"
        )
        results[mode] = {"selected": selected, "candidates": candidates, "rejected": rejected}
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/transport.json"))
    parser.add_argument("--protocol", required=True, choices=["fixed", "recursive"])
    parser.add_argument("--trial", required=True, type=int)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    arrays, meta = observations(config, args.trial, args.protocol)
    name = f"trial_{args.trial:04d}"
    output = args.output / args.protocol / name
    output.mkdir(parents=True, exist_ok=False)
    path = output / "observations.npz"
    np.savez_compressed(path, **arrays)
    if args.protocol == "fixed":
        results = fixed_pool(arrays, meta)
    else:
        results = {}
        for mode in ("free", "constrained"):
            row = identify(
                path,
                name,
                meta["train_groups"],
                meta["validation_groups"],
                output / mode,
                "v",
                meta["replicate"],
                unconstrained=mode == "free",
                trial=True,
            )
            results[mode] = {"selected": row}
    payload = {"trial": args.trial, "protocol": args.protocol, **meta, "models": results}
    (output / "selection.json").write_text(
        json.dumps(payload, indent=2, default=lambda v: v.item()) + "\n", encoding="utf-8"
    )
    for mode, result in results.items():
        print(mode, result["selected"]["terms"])


if __name__ == "__main__":
    main()
