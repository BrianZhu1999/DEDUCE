"""Checks on the matched dust grids and the equation subsets they resolve."""

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest


CASE = Path(__file__).resolve().parents[1] / "cases" / "gravity"


def test_dust_grids():
    common = None
    for n in (16, 32, 64, 128):
        params = CASE / "configs"
        if n != 128:
            params = params / f"n{n}"
        for stage, steps in (("initial", 0), ("dust", 5 * n // 16)):
            lines = (params / f"{stage}.par").read_text(encoding="utf-8").splitlines()
            assert f"Cactus::cctk_itlast = {steps}" in lines
            for axis in "xyz":
                assert f"CoordBase::d{axis} = {1821 / n}" in lines
        for order, terms in (("second", 4), ("fourth", 6)):
            if n == 16 and terms == 6:
                continue
            with np.load(CASE / "designs" / order / f"n{n}.npz") as a:
                assert a["X"].shape == (384, 16, terms)
                assert np.isfinite(a["X"]).all()
                meta = {k: a[k] for k in ("idx16", "train", "time", "time16", "xyz")}
                if common is None:
                    common = meta
                for k in meta:
                    np.testing.assert_array_equal(meta[k], common[k])
                for tick in (2, 3):
                    at_time = meta["time16"] == tick
                    assert at_time.sum() == 192
                    assert meta["train"][at_time].sum() == 128
                    assert len(np.unique(meta["idx16"][at_time], axis=0)) == 192


@pytest.mark.skipif(
    sys.platform != "linux" or np.finfo(np.longdouble).nmant < 63,
    reason="Dust fits use extended precision on Linux.",
)
def test_dust_models(tmp_path):
    subprocess.run(
        [sys.executable, str(CASE / "discover.py"), "--output", str(tmp_path)], check=True
    )
    second = json.loads((tmp_path / "second/models.json").read_bytes())
    fourth = json.loads((tmp_path / "fourth/models.json").read_bytes())
    assert second == {"7": ["G", "g", "-T"]}
    assert sorted(map(int, fourth)) == [19, 23, 26, 27, 30, 31, 50, 51, 54, 55, 58, 59, 62, 63]
    assert len(json.loads((tmp_path / "second/fits/index.json").read_bytes())["fits"]) == 180
    assert len(json.loads((tmp_path / "fourth/fits.json").read_bytes())) == 567
