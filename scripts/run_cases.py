from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from deduce.fields import generate_transport, generate_flux, generate_compressible_flow_smoke, generate_gravity_smoke
from deduce.results import write_run_record


WRITERS = {
    "transport": generate_transport,
    "flux": generate_flux,
    "compressible_flow": generate_compressible_flow_smoke,
    "gravity": generate_gravity_smoke,
}


def run_case(name: str, config: dict, output: Path) -> dict:
    case_output = output / name
    metadata = WRITERS[name](config, case_output)
    (case_output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    equations = metadata.get("equations", [metadata.get("equation", "")])
    (case_output / "equations.json").write_text(json.dumps({"terms": equations}, indent=2) + "\n", encoding="utf-8")
    write_run_record(case_output, metadata)
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=["transport", "flux", "compressible_flow", "gravity", "all"], required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    names = list(WRITERS) if args.case == "all" else [args.case]
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    results = {}
    for name in names:
        case_config = config[name] if name in config else config
        results[name] = run_case(name, case_config, output)
    write_run_record(output, {"cases": names, "seed": config.get("seed")})
    print(output)


if __name__ == "__main__":
    main()
