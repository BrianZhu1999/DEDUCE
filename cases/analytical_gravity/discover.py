"""Recover a conserved equation from exact metric jets in local charts."""
import argparse
import gzip
import json
from pathlib import Path
import subprocess
import sys

from inputs.spatial.lower import BLOCK_ROWS, PolynomialTable
import recover

ROOT = Path(__file__).resolve().parent
INPUTS = ROOT / "inputs"


def assemble(out):
    table = PolynomialTable(INPUTS / "spatial/formal")
    with gzip.open(INPUTS / "charts.json.gz") as stream:
        charts = json.load(stream)
    if len(charts) != 349:
        raise ValueError("Expected 349 coordinate charts")
    rows = {block: [] for block in BLOCK_ROWS}
    initial, extra = out / "blocks.jsonl.gz", out / "additional.jsonl.gz"
    with gzip.open(extra, "wt") as additional:
        for index, chart in enumerate(charts):
            matrix, denominator = table.exact_physical(chart)
            if index < 336:
                for block, indices in BLOCK_ROWS.items():
                    columns = table.block_cols[block]
                    rows[block].extend([[matrix[i][j] for j in columns] for i in indices])
            else:
                record = dict(id=chart["id"], denominator=str(denominator), integer_rows=matrix)
                print(json.dumps(record), file=additional)
    with gzip.open(initial, "wt") as stream:
        for block, values in rows.items():
            print(json.dumps(dict(block=block, columns=table.block_cols[block],
                                  rows=values)), file=stream)
    recover.main(initial, extra, out / "relations")


def discover(out):
    if not __debug__:
        raise RuntimeError("Exact verification requires Python assertions")
    out.mkdir(parents=True, exist_ok=False)
    assemble(out)

    def run(script, name, *args):
        subprocess.run([sys.executable, "-B", ROOT / script, "--out", out / name,
                        "--archive", INPUTS, *args], check=True)

    run("covariance.py", "linear")
    cov = out / "linear/covariant.json"
    run("symbolic_covariance.py", "nonlinear", "--covariant", cov)
    run("divergence.py", "divergence", "--covariant", cov)
    final = out / "divergence/final.json"
    run("identify.py", "identification", "--covariant", cov, "--final", final)
    run("validate.py", "validation", "--final", final)
    run("audit.py", "certificates", "--run", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    discover(parser.parse_args().output.resolve())
