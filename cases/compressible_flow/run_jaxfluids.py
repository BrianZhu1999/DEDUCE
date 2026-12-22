"""Run JAX-Fluids and export the primitive fields and total energy."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import platform
from pathlib import Path
import sys
import time


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _exporter(case_dir: Path, trajectory: str):
    path = case_dir / "solver" / f"export_fields_{trajectory}.py"
    spec = importlib.util.spec_from_file_location(f"deduce_export_{trajectory}", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load field exporter: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run(case_json: Path, numerical_json: Path, output: Path, grid: int, trajectory: str = "a") -> dict:
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    os.environ["JAX_ENABLE_X64"] = "True"
    try:
        import jax
        jax.config.update("jax_enable_x64", True)
        from jaxfluids import InitializationManager, InputManager, SimulationManager
    except ImportError as exc:
        raise RuntimeError("Install JAX-Fluids in the solver environment.") from exc

    if trajectory not in ("a", "b", "c") or grid not in (24, 48, 96):
        raise ValueError("Choose trajectory a, b or c and grid 24, 48 or 96")
    output.mkdir(parents=True, exist_ok=True)
    case = json.loads(case_json.read_text(encoding="utf-8"))
    numerical = json.loads(numerical_json.read_text(encoding="utf-8"))
    configs = Path(__file__).resolve().parent / "configs"
    profile = "trajectory_b/case48.json" if trajectory == "b" else f"case{grid}_{trajectory}.json"
    if case["initial_condition"] != json.loads((configs / profile).read_bytes())["initial_condition"]:
        raise ValueError(f"The initial state for {trajectory} does not match {profile}")
    for axis in "xyz":
        case["domain"][axis]["cells"] = grid
    case["general"]["case_name"] = f"deduce_ns_{trajectory}_{grid}"
    case["general"]["save_path"] = str((output / "raw").resolve())
    local_case = output / "case.json"
    local_numerical = output / "numerical.json"
    local_case.write_text(json.dumps(case, indent=2) + "\n", encoding="utf-8")
    local_numerical.write_text(json.dumps(numerical, indent=2) + "\n", encoding="utf-8")

    start = time.perf_counter()
    inputs = InputManager(str(local_case), str(local_numerical))
    simulation = SimulationManager(inputs)
    simulation.simulate(InitializationManager(inputs).initialization())
    run_record = {
        "grid": grid,
        "trajectory": trajectory,
        "raw_path": str(Path(simulation.output_writer.save_path_domain).resolve()),
        "host": platform.node(),
        "python": sys.version,
        "jax": jax.__version__,
        "device": [str(device) for device in jax.devices()],
        "wall_seconds": time.perf_counter() - start,
        "case_sha256": _sha256(local_case),
        "numerical_sha256": _sha256(local_numerical),
    }
    encoded_run = json.dumps(run_record, indent=2) + "\n"
    (output / "run.json").write_text(encoded_run, encoding="utf-8")
    (output / f"run{grid}.json").write_text(encoded_run, encoding="utf-8")
    exporter = _exporter(Path(__file__).resolve().parent, trajectory)
    exporter.convert(output, grid)
    return run_record


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", type=Path, required=True)
    parser.add_argument("--numerical", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--grid", type=int, choices=(24, 48, 96), required=True)
    parser.add_argument("--trajectory", choices=("a", "b", "c"), default="a")
    args = parser.parse_args()
    print(json.dumps(run(args.case, args.numerical, args.output, args.grid, args.trajectory), indent=2))


if __name__ == "__main__":
    main()
