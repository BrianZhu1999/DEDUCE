"""Run the published JAX-Fluids protocol and export equation-discovery fields.

The solver itself is the released JAX-Fluids package. This entry keeps the
paper's case JSON, numerical JSON and field export in one repository-relative
workflow; it does not contain a second analytic field generator.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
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
    if platform.node().lower() != "super-server":
        raise RuntimeError("The compressible-flow solver is restricted to super-server.")
    try:
        import jax
        from jaxfluids import InitializationManager, InputManager, SimulationManager
    except ImportError as exc:
        raise RuntimeError("Install JAX-Fluids in the super-server environment before running this case.") from exc

    output.mkdir(parents=True, exist_ok=True)
    case = json.loads(case_json.read_text(encoding="utf-8"))
    numerical = json.loads(numerical_json.read_text(encoding="utf-8"))
    for axis in "xyz":
        case["domain"][axis]["cells"] = grid
    case["general"]["case_name"] = f"deduce_ns_{trajectory}_{grid}"
    case["general"]["save_path"] = str((output / "raw").resolve())
    local_case = output / "case.json"
    local_numerical = output / "numerical.json"
    local_case.write_text(json.dumps(case, indent=2) + "\n", encoding="utf-8")
    local_numerical.write_text(json.dumps(numerical, indent=2) + "\n", encoding="utf-8")

    import os
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["JAX_ENABLE_X64"] = "True"
    start = time.perf_counter()
    inputs = InputManager(str(local_case), str(local_numerical))
    simulation = SimulationManager(inputs)
    simulation.simulate(InitializationManager(inputs).initialization())
    run_record = {
        "grid": grid,
        "trajectory": trajectory,
        "raw_path": str(simulation.output_writer.save_path_domain),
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
