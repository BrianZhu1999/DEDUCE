"""Periodic transport with prescribed velocity profiles and diffusion."""

from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.integrate import solve_ivp


LENGTH = 2 * np.pi


def _initial_averages(rng, n):
    """Average a random four-mode initial field over the fine cells."""
    mean = rng.uniform(0.8, 1.2)
    amplitudes = rng.uniform(0.08, 0.2, 4) / np.arange(1, 5)
    phases = rng.uniform(-np.pi, np.pi, 4)
    nodes, weights = np.polynomial.legendre.leggauss(8)
    dx = LENGTH / n
    centres = (np.arange(n) + 0.5) * dx
    points = centres[:, None] + 0.5 * dx * nodes[None, :]
    values = mean + sum(
        a * np.cos(k * points + phi)
        for k, (a, phi) in enumerate(zip(amplitudes, phases), start=1)
    )
    return 0.5 * (values @ weights)


def _solve(initial, velocity, diffusivity, t):
    """Integrate the finite-volume balance with shared periodic face fluxes."""
    n = initial.size
    dx = LENGTH / n
    faces = np.arange(n + 1)
    half_speed = velocity(faces * dx) / 2
    half_speed[-1] = half_speed[0]
    values = np.column_stack((half_speed + diffusivity / dx, half_speed - diffusivity / dx))
    cells = np.column_stack(((faces - 1) % n, faces % n))
    flux = sparse.csr_matrix(
        (values.ravel(), (np.repeat(faces, 2), cells.ravel())), shape=(n + 1, n)
    )
    state = ((flux[:-1] - flux[1:]) / dx).tocsr()

    # The last coordinate integrates the net flux through the domain boundary.
    boundary = flux.getrow(0) - flux.getrow(n)
    jac = sparse.bmat([[state, None], [boundary, sparse.csr_matrix((1, 1))]], format="csr")

    def rhs(time, y):
        return np.r_[state @ y[:-1], (boundary @ y[:-1]).item()]

    result = solve_ivp(
        rhs, (t[0], t[-1]), np.r_[initial, 0.0], t_eval=t,
        method="BDF", jac=jac, rtol=1e-9, atol=1e-11,
    )
    if not result.success or not np.isfinite(result.y).all():
        raise RuntimeError(result.message)
    return result.y[:-1].T


def _trajectory(config, condition, group, x, t):
    clean_seed, noise_seed = condition["seeds"][group]
    split = 0 if group < 4 else 1
    rng = np.random.default_rng(np.random.SeedSequence([config["seed"], clean_seed, split, group]))
    phase = rng.uniform(-np.pi, np.pi)

    def velocity(points):
        return 1 + condition["amplitude"] * np.sin(condition["harmonic"] * points + phase)

    initial = _initial_averages(rng, config["grid"]["fine_nx"])
    fine = _solve(initial, velocity, config["physics"]["diffusivity"], t)
    clean = fine.reshape(t.size, x.size, -1).mean(axis=-1)
    sigma = condition["noise"] * float(np.sqrt(np.mean(clean ** 2)))
    observed = clean + sigma * np.random.default_rng(noise_seed).normal(size=clean.shape)
    return observed, np.broadcast_to(velocity(x), clean.shape), clean


def generate_conditions(config: dict, output: Path) -> dict:
    """Write one observation archive per velocity profile and noise level."""
    grid = config["grid"]
    if grid["fine_nx"] % grid["nx"]:
        raise ValueError("Each observation cell must contain a whole number of fine cells.")
    x = (np.arange(grid["nx"]) + 0.5) * (LENGTH / grid["nx"])
    t = np.linspace(0, grid["t_max"], grid["nt"])
    conditions = []
    for condition in config["conditions"]:
        name = condition["id"]
        if not name.isalnum() or len(condition["seeds"]) != 9:
            raise ValueError("Expected an alphanumeric condition ID and nine pairs of seeds.")
        trajectories = [_trajectory(config, condition, group, x, t) for group in range(9)]
        u, a, clean = (np.stack(values) for values in zip(*trajectories))
        path = Path(name) / "observations.npz"
        (output / name).mkdir(parents=True, exist_ok=True)
        np.savez_compressed(output / path, u=u, a=a, clean=clean, x=x, t=t)
        conditions.append({
            "id": name, "profile": condition["profile"], "noise": condition["noise"],
            "path": path.as_posix(),
        })
    return {
        "fields": ["u", "a", "clean"], "shape": [9, t.size, x.size],
        "units": {"x": "1", "t": "1", "u": "1", "a": "1", "clean": "1"},
        "equation": "u_t + (a u)_x = D u_xx", "diffusivity": config["physics"]["diffusivity"],
        "train_groups": [0, 1, 2, 3], "validation_groups": [4, 5, 6, 7, 8],
        "conditions": conditions,
    }
