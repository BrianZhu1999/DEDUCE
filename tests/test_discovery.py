import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from deduce import ConstraintCompiler, fit_implicit, fit_sparse


def test_inconsistent_constraints():
    with pytest.raises(ValueError, match="inconsistent"):
        ConstraintCompiler().compile([[1], [1]], [1, 2])


def test_refit_retains_constraint():
    result = ConstraintCompiler().compile([[1, 1]], [1])
    c, info = fit_sparse(np.eye(2), [[1 - 2e-9], [2e-9]], constraints=result)
    np.testing.assert_array_equal(c, [1, 0])
    assert info["constraint_residual"] == 0
    assert result.rank == 1


def test_protected_small_coefficient():
    result = ConstraintCompiler().compile([[1, 0]], [1e-9])
    c = ConstraintCompiler().solve(np.eye(2), [0, 0], result, threshold=1e-8)
    np.testing.assert_allclose(c, [1e-9, 0], atol=0)


def test_implicit_subspace():
    X = np.array([[1, 1, 1]])
    basis, info = fit_implicit(X)
    assert info["dimension"] == 2
    np.testing.assert_allclose(basis @ basis.T, np.eye(2), atol=1e-13)
    np.testing.assert_allclose(X @ basis.T, 0, atol=1e-13)
    result = ConstraintCompiler().compile([[1, 0, 0]], [0])
    basis, info = fit_implicit(X, result)
    assert info["dimension"] == 1
    np.testing.assert_allclose(abs(basis[0]), [0, 2**-0.5, 2**-0.5], atol=1e-13)
    with pytest.raises(ValueError, match="zero vector"):
        fit_implicit(X, ConstraintCompiler().compile(np.eye(3), np.zeros(3)))


@pytest.mark.parametrize("y", [np.eye(2), [1], [1, np.nan], [2j, 1]])
def test_invalid_observations(y):
    with pytest.raises(ValueError):
        fit_sparse(np.eye(2), y)


def test_cli(tmp_path):
    archive, out = tmp_path / "data.npz", tmp_path / "result.json"
    command = [sys.executable, str(Path(__file__).resolve().parents[1] / "scripts/run_discovery.py"),
               "--features", str(archive), "--output", str(out)]
    np.savez(archive, X=np.eye(2), A=[[1, 1]], y=[0, 0])
    assert subprocess.run(command).returncode != 0
    assert not out.exists()
    np.savez(archive, X=[[1, 1], [2, 2]])
    subprocess.run(command + ["--implicit"], check=True)
    c, = json.loads(out.read_text())["basis"]
    np.testing.assert_allclose(abs(np.array(c)), 2**-0.5)
