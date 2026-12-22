"""Run a Cactus stage and index its spatial fields."""

import json
import os
from pathlib import Path
import subprocess

from carpet import collect
from initial import pack, file_sha


def run(executable: Path, grid: int, output: Path, *, corrected=None, launcher="mpirun"):
    executable = executable.resolve(strict=True)
    stage = "initial" if corrected is None else "dust"
    params = Path(__file__).resolve().parent / "configs"
    if grid != 128:
        params = params / f"n{grid}"
    source = params / f"{stage}.par"
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    parameter_file = output / source.name
    parameter_file.write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
    steps = 0
    if corrected is not None:
        pack(corrected, output, grid)
        steps = 5 * grid // 16
    if f"Cactus::cctk_itlast = {steps}" not in parameter_file.read_text().splitlines():
        raise ValueError(f"Unexpected duration in {source.name}")
    work = output / "tmp"
    work.mkdir()
    env = dict(
        os.environ,
        TMPDIR=str(work),
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        CACTUS_NUM_THREADS="1",
        CACTUS_NUM_PROCS="4",
    )
    command = [launcher, "-np", "4", str(executable), "-L", "3", parameter_file.name]
    with (output / "solver.log").open("x") as log:
        subprocess.run(
            command,
            cwd=output,
            env=env,
            check=True,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    record = {
        "command": command,
        "grid": grid,
        "steps": steps,
        "solver": file_sha(executable),
        "parameters": file_sha(parameter_file),
    }
    if corrected is not None:
        record["initial_data"] = file_sha(output / "initial.bin")
    (output / "run.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return collect(output, grid, steps + 1)
