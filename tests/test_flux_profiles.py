"""Check the prescribed profiles against the results in Extended Data Fig. 1b."""

import csv
import json
from itertools import product
from math import isclose
from pathlib import Path
from statistics import median


ROOT = Path(__file__).resolve().parents[1]


def _records(filename):
    with (ROOT / "manifests" / "results" / filename).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def test_flux_comparison():
    config = json.loads((ROOT / "configs" / "flux.json").read_text(encoding="utf-8"))
    assert config["physics"]["diffusivity"] == 0.04
    assert config["grid"] == {"fine_nx": 512, "nx": 128, "nt": 97, "t_max": 0.4}
    conditions = {c["id"]: c for c in config["conditions"]}
    assert len(conditions) == len(config["conditions"]) == 6
    assert {(c["profile"], c["noise"]) for c in conditions.values()} == set(
        product(("uniform", "slow", "fast"), (0, 0.01))
    )
    for c in conditions.values():
        assert len(c["seeds"]) == 9
        assert all(len(pair) == 2 and all(isinstance(s, int) for s in pair) for pair in c["seeds"])

    records = _records("flux_profiles.csv")
    summaries = [s for s in _records("method_summary.csv")
                 if s["case"] == "flux" and s["protocol"] == "profiles_0_1pct"]
    assert len({s["method"] for s in summaries}) == len(summaries) == 10
    assert len(records) == len(summaries) * len(conditions)
    for r in records:
        c = conditions[r["condition"]]
        assert c["profile"] == r["profile"]
        assert c["noise"] == float(r["noise_fraction"])
        assert float(r["diffusivity"]) == config["physics"]["diffusivity"]
        assert int(r["target_terms"]) + int(r["missing_terms"]) == 3
        assert bool(r["relative_coefficient_error"]) == (r["outcome"] != "no_equation")
    for summary in summaries:
        rows = [r for r in records if r["method"] == summary["method"]]
        assert {r["condition"] for r in rows} == set(conditions)
        assert len(rows) == int(summary["actual_runs"]) == len(conditions)
        exact = sum(r["outcome"] == "exact" for r in rows)
        errors = [float(r["relative_coefficient_error"]) for r in rows if r["relative_coefficient_error"]]
        assert exact == int(summary["complete_recovery"])
        assert isclose(exact / len(rows), float(summary["complete_rate"]))
        assert len(errors) == int(summary["valid_equations"])
        assert isclose(median(errors), float(summary["median_coefficient_error"]))
