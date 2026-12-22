import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from deduce.transport import observations


CONFIG = json.loads((ROOT / "configs" / "transport.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("protocol", ["fixed", "recursive"])
def test_trial_order_and_replay(protocol):
    for trial, speed, noise, draw in [(0, 0.5, 0, 0), (301, 1, 0.01, 1), (719, 2, 0.1, 59)]:
        arrays, meta = observations(CONFIG, trial, protocol)
        assert (meta["speed"], meta["noise"], meta["replicate"]) == (speed, noise, draw)
        assert meta["train_groups"] == [0, 1, 2, 3]
        assert meta["validation_groups"] == [4, 5, 6, 7, 8]
        second, _ = observations(CONFIG, trial, protocol)
        np.testing.assert_array_equal(second["u"], arrays["u"])
        assert np.all(arrays["v"] == speed)
    for invalid in (-1, 720):
        with pytest.raises(ValueError):
            observations(CONFIG, invalid, protocol)


def test_independent_streams():
    fixed, meta = observations(CONFIG, 0, "fixed")
    recursive, other_meta = observations(CONFIG, 0, "recursive")
    assert meta == other_meta
    assert not np.array_equal(fixed["u"], recursive["u"])
    np.testing.assert_array_equal(fixed["x"], recursive["x"])
    np.testing.assert_array_equal(fixed["t"], recursive["t"])
