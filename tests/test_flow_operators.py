from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def flow(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "cases" / "compressible_flow"))
    import discover

    return discover


def test_operator_basis(flow):
    operators = flow.load_operators()
    assert len(operators["expressions"]) == 5028
    assert len(operators["components"]) == 814
    assert flow.expansion(operators).shape == (12414, 280)
    assert operators["direct"][-1] == [5028, 1400]
    assert operators["lift"][-1] == [814, 1400]


def test_exact_affine_constraints(flow):
    from search import impose

    constraint = impose({}, {0: -1, 1: 3})
    assert impose(constraint, {0: -2, 1: 6}) == constraint
    assert impose(constraint, {1: 1}) is None
    result = flow.equations(
        {"jet_labels": [("rho", [])], "expanded_rows": [(0, [0])],
         "expanded_exact": [[[0, -1, 1], [1, 3, 1]]]},
        ["1/3"],
    )
    assert result["rho"] == {}


def test_cross_grid_sparsity(flow):
    # A two-term fit lies at the tolerance boundary; the one-term fit falls outside.
    models = [
        dict(id=i, theta_exact=theta, expanded_nonzero=terms, complexity=(1,), free=1)
        for i, (theta, terms) in enumerate([([1, 0, 0], 3), ([0, 1, 0], 2), ([0, 0, 1], 1)])
    ]
    coarse = {"X": np.array([[0.75, 1.25, 1.5]]), "y": np.zeros(1)}
    fine = {"X": np.array([[1.0, 1.5, 1.75]]), "y": np.zeros(1)}
    rows, selected, minimum = flow.rank_models(models, coarse, fine)
    assert [r["eligible"] for r in rows] == [True, True, False]
    assert minimum["id"] == 0
    assert selected["id"] == 1


def test_richardson_convergence(flow):
    from extrapolate import convergence, limit

    blocks = {(n, f): {k: np.array([3.0 + n**-2]) for k in ("X", "y", "target", "particular", "scalar")}
              for n in flow.GRIDS for f in "ab"}
    check = convergence(blocks)
    assert check["passed"]
    assert check["order_from_training"] == pytest.approx(2)
    result = limit(blocks[48, "a"], blocks[96, "a"], check["order_from_training"])
    np.testing.assert_allclose(result["X"], [3.0], atol=1e-13, rtol=0)
    blocks[96, "b"]["X"] = np.array([4.0])
    assert not convergence(blocks)["passed"]


def test_noise_selection_uses_disjoint_windows(flow, tmp_path):
    from noise import WINDOW, windows

    values = np.arange(3 * WINDOW)
    np.save(tmp_path/"X.npy", np.broadcast_to(values[:, None], (3*WINDOW, 279)).astype("float32"))
    np.save(tmp_path/"y.npy", values)
    np.save(tmp_path/"target.npy", values.reshape(-1, 5))
    training, validation = windows(tmp_path)
    for key in training:
        assert training[key].max() == WINDOW - 1
        assert validation[key].min() == 2 * WINDOW
