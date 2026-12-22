"""Single-speed experiments with independent initial conditions and measurement noise."""

from pathlib import Path

import numpy as np


def _streams(case, trial, protocol):
    if protocol == "uniform":
        noise, seed = divmod(trial, case["repeats"])
        streams = np.random.SeedSequence([case["seed"], noise, seed]).spawn(3)
        return streams, case["speed"], case["noise"][noise], seed, (3, 4)
    cell, seed = divmod(trial, case["repeats"])
    flow, noise = divmod(cell, len(case["noise"]))
    if protocol == "recursive":
        streams = [
            np.random.SeedSequence([case["recursive_seed"], 0, seed, flow, noise, role])
            for role in range(3)
        ]
    elif protocol == "fixed":
        child = np.random.SeedSequence(case["seed"]).spawn(case["repeats"])[seed]
        master = int(child.generate_state(1, dtype=np.uint64)[0])
        streams = np.random.SeedSequence([master, flow, noise]).spawn(3)
    else:
        raise ValueError(f"Unknown transport protocol: {protocol}")
    return streams, case["speeds"][flow], case["noise"][noise], seed, (4, 5)


def observations(config, trial, protocol):
    """Return the measured trajectories, their coordinates and their train/validation split."""
    case = config["uniform" if protocol == "uniform" else "extended"]
    maximum = case["repeats"] * len(case["noise"]) * len(case.get("speeds", [1]))
    if not 0 <= trial < maximum:
        raise ValueError(f"Expected a trial index in [0, {maximum})")
    streams, speed, noise, seed, counts = _streams(case, trial, protocol)
    grid = config["grid"]
    t = np.linspace(0, grid["t_max"], grid["nt"])
    x = np.arange(grid["nx"]) * 2 * np.pi / grid["nx"]
    modes = np.arange(1, config["fourier_modes"] + 1)
    waves = np.exp(1j * modes[:, None] * x[None, :])
    symbol = -1j * speed * modes - case["diffusivity"] * modes**2
    evolution = np.exp(t[:, None] * symbol[None, :])
    measured = []
    for stream, count in zip(streams[:2], counts, strict=True):
        rng = np.random.default_rng(stream)
        for _ in range(count):
            amplitudes = rng.uniform(0.4, 1.0, len(modes)) / modes
            phases = rng.uniform(-np.pi, np.pi, len(modes))
            initial = amplitudes * np.exp(1j * phases)
            clean = np.real((initial[None, :] * evolution) @ waves)
            sigma = noise * np.sqrt(np.mean(clean**2))
            measured.append(clean + sigma * rng.standard_normal(clean.shape))
    u = np.stack(measured)
    meta = {
        "speed": speed,
        "diffusivity": case["diffusivity"],
        "noise": noise,
        "shape": list(u.shape),
        "replicate": seed,
        "train_groups": list(range(counts[0])),
        "validation_groups": list(range(counts[0], sum(counts))),
    }
    return {"u": u, "v": np.full_like(u, speed), "x": x, "t": t}, meta


def generate_conditions(config: dict, output: Path) -> dict:
    conditions = []
    for block, protocol, prefix in [("uniform", "uniform", "s60"), ("extended", "fixed", "s720")]:
        for trial in config[block]["trials"]:
            name = f"{prefix}_{trial:03d}"
            arrays, meta = observations(config, trial, protocol)
            path = Path(name) / "observations.npz"
            (output / name).mkdir(parents=True, exist_ok=True)
            np.savez_compressed(output / path, **arrays)
            conditions.append({"id": name, "path": path.as_posix(), **meta})
    return {
        "fields": ["u", "v"],
        "conditions": conditions,
        "units": {"x": "1", "t": "1", "u": "1", "v": "1"},
        "equation": "u_t + (v u)_x = D u_xx",
    }
