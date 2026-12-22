"""Deterministic field generators used by the smoke and case workflows."""

from __future__ import annotations

from pathlib import Path
import json
import numpy as np


def _grid(config: dict) -> tuple[np.ndarray, np.ndarray]:
    nx = int(config["grid"]["nx"])
    nt = int(config["grid"]["nt"])
    x = np.linspace(0.0, 2.0 * np.pi, nx, endpoint=False)
    t = np.linspace(0.0, float(config["grid"]["t_max"]), nt)
    return x, t


def generate_transport(config: dict, output: Path) -> dict:
    """Generate periodic scalar advection-diffusion observations."""
    x, t = _grid(config)
    speed = float(config["physics"]["speed"])
    diffusivity = float(config["physics"]["diffusivity"])
    modes = np.asarray(config["physics"]["modes"], dtype=float)
    amplitudes = np.asarray(config["physics"]["amplitudes"], dtype=float)
    u = np.zeros((t.size, x.size), dtype=float)
    for mode, amplitude in zip(modes, amplitudes):
        u += amplitude * np.sin(mode * (x[None, :] - speed * t[:, None]))
        u *= np.exp(-diffusivity * mode * mode * t[:, None])
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "observations.npz", x=x, t=t, u=u)
    return {"fields": ["u"], "shape": list(u.shape), "units": {"x": "1", "t": "1", "u": "1"},
            "equation": "u_t + v u_x = D u_xx", "speed": speed, "diffusivity": diffusivity}


def generate_flux(config: dict, output: Path) -> dict:
    """Generate a variable-coefficient conservative flux field."""
    if "conditions" in config:
        from .flux import generate_conditions

        return generate_conditions(config, output)

    x, t = _grid(config)
    diffusivity = float(config["physics"]["diffusivity"])
    amplitude = float(config["physics"]["coefficient_amplitude"])
    offset = float(config["physics"]["coefficient_offset"])
    a = offset + amplitude * np.cos(x)[None, :]
    u = np.exp(-0.35 * t[:, None]) * (0.55 + 0.25 * np.sin(x[None, :] - 0.4 * t[:, None]))
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "observations.npz", x=x, t=t, u=u, a=np.broadcast_to(a, u.shape))
    return {"fields": ["u", "a"], "shape": list(u.shape), "units": {"x": "1", "t": "1", "u": "1", "a": "1"},
            "equation": "u_t + (a u)_x = D u_xx", "diffusivity": diffusivity}


def generate_compressible_flow_smoke(config: dict, output: Path) -> dict:
    """Generate a compact smooth 3-D flow fixture with Navier-Stokes fields."""
    n = int(config["grid"]["n"])
    x = (np.arange(n) + 0.5) / n
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    rho = 1.0 + 0.04 * np.sin(2 * np.pi * X) * np.cos(2 * np.pi * Y)
    u = 0.18 * np.sin(2 * np.pi * Y)
    v = 0.14 * np.sin(2 * np.pi * Z)
    w = 0.12 * np.sin(2 * np.pi * X)
    energy = 2.5 + 0.03 * np.cos(2 * np.pi * (X + Y + Z))
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "fields.npz", x=x, rho=rho, u=u, v=v, w=w, energy=energy)
    return {"fields": ["rho", "u", "v", "w", "energy"], "shape": [n, n, n],
            "units": {"x": "1", "rho": "1", "u": "1", "v": "1", "w": "1", "energy": "1"},
            "equations": ["mass conservation", "three momentum equations", "total energy conservation"]}


def generate_gravity_smoke(config: dict, output: Path) -> dict:
    """Generate an analytic metric and matter fixture for schema tests."""
    n = int(config["grid"]["n"])
    r = np.linspace(float(config["grid"]["r_min"]), float(config["grid"]["r_max"]), n)
    mass = float(config["physics"]["mass"])
    cosmological = float(config["physics"]["cosmological_constant"])
    lapse = 1.0 - 2.0 * mass / r - cosmological * r * r / 3.0
    rho = float(config["physics"]["dust_density"]) * np.exp(-r / r.max())
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "fields.npz", r=r, lapse=lapse, dust_density=rho)
    return {"fields": ["lapse", "dust_density"], "shape": [n], "units": {"r": "1", "lapse": "1", "dust_density": "1"},
            "equations": ["Einstein field equation", "covariant conservation"]}
