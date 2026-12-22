from collections import Counter
import csv
import json
from math import isclose, sqrt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def rows(name):
    with (ROOT / "manifests/results" / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def test_comparison_entries():
    entries = json.loads((ROOT / "baselines/adapter_manifest.json").read_bytes())["records"]
    for spec in entries.values():
        assert (ROOT / spec["entrypoint"]).is_file()
        if "protocol" in spec:
            assert (ROOT / spec["protocol"]).is_file()
    results = rows("scalar_equations.csv")
    assert len(results) == 195
    for case, count in (("transport", 15), ("flux", 6)):
        by_case = [r for r in results if r["case"] == case]
        methods = set(entries["scalar_transport" if case == "transport" else case]["methods"])
        methods.update(entries["external"]["methods"])
        methods.add("DEDUCE")
        assert len({r["condition"] for r in by_case}) == count
        assert Counter(r["method"] for r in by_case) == {m: count for m in methods}
        assert len({(r["condition"], r["method"]) for r in by_case}) == len(by_case)


def test_transfer_errors():
    records = rows("transport_forecasts.csv")
    assert len({(r["method"], r["speed_ratio"]) for r in records}) == len(records) == 12
    for r in records:
        assert int(r["frames"]) == 80 and int(r["initial_fields"]) == 5
        error = sqrt(float(r["error_sum_squares"]) / float(r["reference_sum_squares"]))
        assert isclose(error * 100, float(r["error_pct"]))


def test_selection_records():
    fixed = rows("transport_fixed.csv")
    recursive = rows("transport_recursive.csv")
    assert len(fixed) == 2160 and len(recursive) == 1440
    assert Counter(r["terms"] for r in fixed if r["constraint"] == "reversed") == {
        "flux": 712, "flux+uxx": 8}
    assert sum(int(r["complete_recovery"]) for r in recursive if r["method"] == "DEDUCE") == 720
    assert sum(int(r["complete_recovery"]) for r in recursive if r["method"] != "DEDUCE") == 1
    models = rows("gravity_fourth_order.csv")
    assert len(models) == 189
    for n in (32, 64, 128):
        assert {int(r["mask"]) for r in models if int(r["n"]) == n} == set(range(1, 64))
    assert sum(r["adaptive_retained"] == "True" for r in models if r["n"] == "128") == 14
