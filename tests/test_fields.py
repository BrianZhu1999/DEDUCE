from pathlib import Path
import json
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from deduce.discovery import ConstraintCompiler
from deduce.fields import generate_flux, generate_transport


ROOT = Path(__file__).resolve().parents[1]


def test_transport_shape(tmp_path):
    meta = generate_transport(
        {"grid": {"nx": 16, "nt": 9, "t_max": 0.2},
         "physics": {"speed": 1, "diffusivity": 0.05, "modes": [1], "amplitudes": [0.5]}},
        tmp_path,
    )
    assert meta["shape"] == [9, 16]
    with np.load(tmp_path / "observations.npz") as archive:
        assert archive["u"].shape == (9, 16)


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
