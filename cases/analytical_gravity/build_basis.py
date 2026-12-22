"""Compile conserved geometric tensors in four and five dimensions."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def build(directory):
    directory.mkdir(parents=True, exist_ok=False)
    metric = ROOT / "inputs/metric"

    def run(script, *args):
        print(script, *args, flush=True)
        subprocess.run([sys.executable, "-B", ROOT / "compiler" / script, *map(str, args)],
                       cwd=directory, check=True,
                       env=dict(os.environ, PYTHONHASHSEED="0", OPENBLAS_NUM_THREADS="1"))

    for dim in (4, 5):
        syntax = f"syntax{dim}"
        run("syntax9.py", dim, "generate", syntax, "--history", metric)
        run("syntax9_cert.py", dim, syntax, syntax + "_cert", "--history", metric)
        run("syntax9_upper.py", dim, syntax + "_cert", syntax + "_upper", "--history", metric)
        run("normal9.py", dim, metric, f"normal{dim}")
        run("div9.py", dim, f"div{dim}", "--source", f"normal{dim}")
        run("lift9.py", dim, ".", f"lift{dim}", "--history", metric)
    run("export9.py", ".", "quadratic")
    run("syntax_normal92.py", "formal", ".")
    run("lift92.py", ".", "lift")
    run("div92.py", ".", "div")
    run("export92.py", ".", "expressions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    build(parser.parse_args().output.resolve())
