"""Run a scalar comparison on a single observation set."""

import argparse
import importlib
import json
import os
from pathlib import Path
import sys

METHODS = {
    "WeakIdent": ("weak_ident", "model.py", 25, 420),
    "SGA-PDE": ("genetic", "codes/configure.py", 420, 420),
    "DeepMoD": ("deep_mod", "src/deepymod_torch/DeepMod.py", 30, 180),
    "DISCOVER": ("symbolic", "dso/dso/core_pde.py", 420, 420),
    "PIGP": ("pigp", None, 3600, 180),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--condition", dest="case", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--upstream", type=Path)
    parser.add_argument("--seconds", type=int)
    args = parser.parse_args()
    method, entry, uniform, flux = METHODS[args.method]
    if entry:
        if not args.upstream or not (args.upstream / entry).is_file():
            parser.error("--upstream must contain " + entry)
        os.environ["DEDUCE_UPSTREAM"] = str(args.upstream.resolve())
    args.data = args.data.resolve()
    meta = json.loads((args.data / "metadata.json").read_text(encoding="utf-8"))
    if not args.case.replace("_", "").isalnum() or args.case not in {
        r["id"] for r in meta["conditions"]
    }:
        parser.error("Unknown condition")
    if args.seconds is None:
        args.seconds = flux if "a" in meta["fields"] else uniform
    if args.seconds <= 0:
        parser.error("Use a positive time limit")
    args.seed = 0
    args.iterations = 100
    args.pretrain = 20
    args.generations = 25
    args.samples = 3000 if args.method == "DISCOVER" else (512 if "a" in meta["fields"] else 510)
    args.target = 0
    out = args.output.resolve() / args.method / args.case
    out.mkdir(parents=True, exist_ok=False)
    os.chdir(out)
    sys.dont_write_bytecode = True
    module = importlib.import_module(method)
    module.run_case(args, out)
    result = out / "result.json"
    record = json.loads(result.read_text(encoding="utf-8"))
    if record.get("error"):
        raise RuntimeError(record["error"])
    print(result)


if __name__ == "__main__":
    main()
