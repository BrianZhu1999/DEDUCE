from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from deduce.fields import generate_transport, generate_flux
from deduce.results import write_run_record


WRITERS = {
    "transport": generate_transport,
    "flux": generate_flux,
}


def run_case(name: str, config: dict, output: Path) -> dict:
    case_output = output / name
    metadata = WRITERS[name](config, case_output)
    (case_output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    write_run_record(case_output, metadata)
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=["transport", "flux", "all"], required=True)
    parser.add_argument("--config", type=Path, help="case file or JSON object keyed by case")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    names = list(WRITERS) if args.case == "all" else [args.case]
    if args.config:
        config = json.loads(args.config.read_text(encoding="utf-8"))
        if args.case == "all" and not all(name in config for name in names):
            parser.error("--case all takes a combined configuration; omit --config for the defaults")
    else:
        folder = Path(__file__).resolve().parents[1] / "configs"
        config = {name: json.loads((folder / f"{name}.json").read_bytes()) for name in names}
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    for name in names:
        case_config = config[name] if name in config else config
        run_case(name, case_config, output)
    write_run_record(output, {"cases": names})
    print(output)


if __name__ == "__main__":
    main()
