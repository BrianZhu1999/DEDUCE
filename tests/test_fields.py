from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from deduce.fields import generate_transport, generate_flux, generate_compressible_flow_smoke, generate_gravity_smoke


def test_transport_shape(tmp_path):
    meta = generate_transport({"grid": {"nx": 16, "nt": 9, "t_max": 0.2}, "physics": {"speed": 1, "diffusivity": .05, "modes": [1], "amplitudes": [.5]}}, tmp_path)
    assert meta["shape"] == [9, 16]


def test_flux_schema(tmp_path):
    generate_flux({"grid": {"nx": 16, "nt": 9, "t_max": 0.2}, "physics": {"diffusivity": .02, "coefficient_amplitude": .2, "coefficient_offset": .8}}, tmp_path)
    assert set(__import__("numpy").load(tmp_path / "observations.npz").files) == {"x", "t", "u", "a"}


def test_compressible_and_gravity(tmp_path):
    c = generate_compressible_flow_smoke({"grid": {"n": 6}, "physics": {}}, tmp_path / "flow")
    g = generate_gravity_smoke({"grid": {"n": 12, "r_min": 2.2, "r_max": 12}, "physics": {"mass": 1, "cosmological_constant": .02, "dust_density": 1}}, tmp_path / "gravity")
    assert c["shape"] == [6, 6, 6]
    assert g["shape"] == [12]
