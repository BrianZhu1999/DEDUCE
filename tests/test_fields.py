from pathlib import Path
import json
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from deduce.discovery import ConstraintCompiler
from deduce.fields import generate_flux, generate_transport


ROOT = Path(__file__).resolve().parents[1]


def test_transport_shape(tmp_path):
    config = json.loads((ROOT / "configs" / "transport.json").read_text(encoding="utf-8"))
    cases = generate_transport(config, tmp_path)["conditions"]
    assert len(cases) == 15
    expected = {(0.05, 1, n) for n in [0, 0.01, 0.05]}
    expected.update((0.08, v, n) for v in [0.5, 1, 2] for n in [0, 0.01, 0.05, 0.1])
    assert {(row["diffusivity"], row["speed"], row["noise"]) for row in cases} == expected
    for row in cases:
        count = 7 if row["diffusivity"] == 0.05 else 9
        assert row["train_groups"] + row["validation_groups"] == list(range(count))
        with np.load(tmp_path / row["path"]) as archive:
            assert set(archive.files) == {"u", "v", "x", "t"}
            assert archive["u"].shape == archive["v"].shape == (count, 97, 64)
            assert np.all(archive["v"] == row["speed"])


def test_flux_schema(tmp_path):
    config = json.loads((ROOT / "configs" / "flux.json").read_text(encoding="utf-8"))
    meta = generate_flux(config, tmp_path)
    assert len(meta["conditions"]) == 6
    for condition in meta["conditions"]:
        with np.load(tmp_path / condition["path"]) as archive:
            assert set(archive.files) == {"x", "t", "u", "a", "clean"}
            assert archive["u"].shape == (9, 97, 128)


def test_constraint_compiler():
    result = ConstraintCompiler().compile(np.array([[1.0, 1.0]]), np.array([1.0]))
    assert result.rank == 1
    assert result.null_dim == 1
    coefficients = ConstraintCompiler().solve(np.eye(2), np.array([0.25, 0.75]), result)
    assert np.isclose(coefficients.sum(), 1.0)
