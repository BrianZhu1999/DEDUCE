from __future__ import annotations

import ast
import hashlib
import json
import os
import platform
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


class SharedExpressionCache:
    """Cache normalized expression trees and repeated feature evaluations."""
    def __init__(self):
        self._norm = {}
        self._features = {}

    def normalize(self, expr: Any) -> Any:
        key = json.dumps(expr, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        if key in self._norm:
            return self._norm[key]
        if isinstance(expr, list) and expr:
            op, *args = expr
            args = [self.normalize(a) for a in args]
            if op in {"Mul", "Add"}:
                args = sorted(args, key=lambda x: json.dumps(x, sort_keys=True, ensure_ascii=False))
            out = [op, *args]
        else:
            out = expr
        self._norm[key] = out
        return out

    def feature(self, key: str, fn):
        if key not in self._features:
            self._features[key] = fn()
        return self._features[key]


@dataclass
class ConstraintResult:
    rank: int
    null_dim: int
    particular: np.ndarray
    nullspace: np.ndarray
    residual: float


class ConstraintCompiler:
    def compile(self, A: np.ndarray, d: np.ndarray, rtol: float = 1e-10) -> ConstraintResult:
        A = np.asarray(A, dtype=float)
        d = np.asarray(d, dtype=float).reshape(-1)
        if A.ndim != 2 or A.shape[0] != d.size:
            raise ValueError("constraint dimensions do not match")
        u, s, vh = np.linalg.svd(A, full_matrices=True)
        rank = int(np.sum(s > (s[0] * rtol if s.size else 0.0)))
        b0 = np.linalg.lstsq(A, d, rcond=rtol)[0]
        N = vh[rank:].T.copy()
        residual = float(np.linalg.norm(A @ b0 - d) / max(1.0, np.linalg.norm(d)))
        return ConstraintResult(rank, int(N.shape[1]), b0, N, residual)

    def solve(self, X: np.ndarray, y: np.ndarray, result: ConstraintResult, threshold: float = 0.0):
        if result.null_dim:
            c = np.linalg.lstsq(X @ result.nullspace, y - X @ result.particular, rcond=None)[0]
            b = result.particular + result.nullspace @ c
        else:
            b = result.particular.copy()
        if threshold > 0:
            scale = max(1.0, float(np.max(np.abs(b))))
            b[np.abs(b) < threshold * scale] = 0.0
        return b


def prescreen(expressions, cache: SharedExpressionCache):
    t0 = time.perf_counter()
    normalized = [cache.normalize(x) for x in expressions]
    keys = [json.dumps(x, sort_keys=True, separators=(",", ":"), ensure_ascii=False) for x in normalized]
    unique = list(dict.fromkeys(keys))
    return normalized, {"input": len(expressions), "unique": len(unique),
                        "removed": len(expressions) - len(unique),
                        "seconds": time.perf_counter() - t0}


def fit_sparse(X, y, threshold=1e-8, constraints=None):
    t0 = time.perf_counter()
    if constraints is None:
        coef = np.linalg.lstsq(X, y, rcond=None)[0]
    else:
        coef = ConstraintCompiler().solve(X, y, constraints, threshold=0.0)
    scale = max(1.0, float(np.max(np.abs(coef))))
    sparse = coef.copy()
    sparse[np.abs(sparse) < threshold * scale] = 0.0
    return sparse, {"fit_seconds": time.perf_counter() - t0,
                    "residual": float(np.linalg.norm(X @ sparse - y) / max(1.0, np.linalg.norm(y))),
                    "nonzero": int(np.count_nonzero(sparse))}


def device_inventory():
    try:
        import torch
        gpus = [{"index": i, "name": torch.cuda.get_device_name(i),
                 "memory_total": int(torch.cuda.get_device_properties(i).total_memory)}
                for i in range(torch.cuda.device_count())]
    except Exception:
        gpus = []
    return {"hostname": platform.node(), "cpu_threads": os.cpu_count(),
            "gpu_count": len(gpus), "gpus": gpus,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}


def json_rows(path: Path):
    with Path(path).open(encoding="utf-8") as f:
        return json.load(f)


def read_csv(path: Path):
    import csv
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def gpu_probe(device_count: int):
    """Measure the actual shared-core dispatch overhead, never call this a solver speedup."""
    import concurrent.futures
    def one(i):
        t = time.perf_counter()
        x = np.linspace(0, 1, 250000, dtype=float)
        _ = np.sin(x).dot(np.cos(x))
        return time.perf_counter() - t
    t = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, device_count)) as ex:
        vals = list(ex.map(one, range(max(1, device_count))))
    return {"workers": max(1, device_count), "wall_seconds": time.perf_counter() - t,
            "worker_seconds": vals}
