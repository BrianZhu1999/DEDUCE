"""Run the Einstein Toolkit parameter files used by the gravity protocol.

The executable is supplied by the Einstein Toolkit installation on
``super-server``. Parameter files and the output directory remain in the
repository workflow so that the numerical-relativity case uses the same
initial-data and evolution settings as the paper.
"""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path
import subprocess
import sys
import time


def run(executable: Path, parameter_file: Path, output: Path, *, mpi: int = 1,
        launcher: str = "mpirun", cactus_level: int = 3) -> dict:
    if platform.node().lower() != "super-server":
        raise RuntimeError("The Einstein Toolkit evolution is restricted to super-server.")
    output.mkdir(parents=True, exist_ok=True)
    local_par = output / parameter_file.name
    local_par.write_text(parameter_file.read_text(encoding="utf-8"), encoding="utf-8")
    command = [launcher, "-np", str(mpi), str(executable), "-L", str(cactus_level), local_par.name]
    started = time.perf_counter()
    completed = subprocess.run(command, cwd=output, text=True, capture_output=True, check=True)
    record = {
        "executable": str(executable),
        "parameter_file": str(parameter_file),
        "output": str(output),
        "mpi_processes": mpi,
        "command": command,
        "host": platform.node(),
        "python": sys.version,
        "wall_seconds": time.perf_counter() - started,
        "stdout_tail": completed.stdout[-4000:],
        "stderr_tail": completed.stderr[-4000:],
    }
    (output / "run.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--executable", type=Path, required=True)
    parser.add_argument("--parameter-file", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mpi", type=int, default=1)
    parser.add_argument("--launcher", default="mpirun")
    parser.add_argument("--cactus-level", type=int, default=3)
    args = parser.parse_args()
    print(json.dumps(run(args.executable, args.parameter_file, args.output,
                         mpi=args.mpi, launcher=args.launcher,
                         cactus_level=args.cactus_level), indent=2))


if __name__ == "__main__":
    main()
