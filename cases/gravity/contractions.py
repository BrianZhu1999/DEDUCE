"""Evaluate the archived canonical contractions in a pointwise constant affine coordinate frame."""
import json
from fractions import Fraction
from functools import cache
from pathlib import Path
import numpy as np
import opt_einsum as oe

ETA = np.diag([-1.0, 1.0, 1.0, 1.0])
COLUMNS = ("metric", "order2", "order4_A", "order4_B")


@cache
def catalogue():
    rows = json.loads((Path(__file__).resolve().parent / "operators/fourth.json").read_bytes())
    terms = []
    for row in rows:
        fam = row["family"]
        pairs = row["slot_pairs"]
        dims = tuple(map(int, fam[1:]))
        ranks = [2 + d for d in dims]
        n = sum(ranks)
        # Each contracted pair shares its index. Exactly one endpoint receives the inverse metric sign.
        label = {}
        sign = set()
        for k, (i, j) in enumerate(pairs):
            label[i] = label[j] = oe.get_symbol(k + 1)
            if j < n:
                sign.add(i)
        pos = 0
        subs = []
        flags = []
        for r, d in zip(ranks, dims):
            subs.append("a" + "".join(label[pos + i] for i in range(r)))
            flags.append((d, tuple(i for i in range(r) if pos + i in sign)))
            pos += r
        traced = label[n] == label[n + 1]
        equation = ",".join(subs) + "->a" + ("" if traced else label[n] + label[n + 1])
        weights = tuple(
            np.longdouble(Fraction(row[c]).numerator) / Fraction(row[c]).denominator
            for c in COLUMNS
        )
        terms.append((equation, flags, traced, weights))
    assert len(terms) == 838
    return terms


def affine_pull(a, L):
    """At each point transform all covariant indices by the same constant linear map."""
    for axis in range(1, a.ndim):
        t = np.moveaxis(a, axis, -1)
        s = t.shape
        t = (t.reshape(s[0], -1, 4) @ L).reshape(s)
        a = np.moveaxis(t, -1, axis)
    return a


def frame(g, T):
    gi = np.linalg.inv(g)
    if np.all(g[:, 0, 0] < 0):
        # The time coordinate vector supplies a timelike observer, including in vacuum.
        u = np.zeros((len(g), 4, 1))
        u[:, 0, 0] = 1 / np.sqrt(-g[:, 0, 0])
    else:
        val, vec = np.linalg.eigh(g)
        assert np.all(val[:, 0] < 0) and np.all(val[:, 1] > 0)
        u = vec[:, :, :1] / np.sqrt(-val[:, 0, None, None])
    # For dust use its unique massive timelike eigendirection; all other tensors remain evaluable.
    v = gi @ T[:, :, 0, None]
    n = -(v.swapaxes(-1, -2) @ g @ v)[:, 0, 0]
    ok = n > 0
    u[ok] = v[ok] / np.sqrt(n[ok, None, None])
    L = np.linalg.cholesky(gi + 2 * u @ u.swapaxes(1, 2))
    M = L.swapaxes(1, 2) @ g @ L
    if not np.allclose(M, ETA, atol=1e-12, rtol=1e-12):
        # Positive frame generally differs from a Lorentz frame by an ordinary rotation.
        eig, Q = np.linalg.eigh(M)
        assert np.all(eig[:, 0] < 0) and np.all(eig[:, 1:] > 0)
        L = L @ (Q / np.sqrt(abs(eig))[:, None, :])
    np.testing.assert_allclose(
        L.swapaxes(1, 2) @ g @ L, np.broadcast_to(ETA, g.shape), rtol=1e-11, atol=1e-11
    )
    return L


@cache
def expression(eq, flags, batch):
    return oe.contract_expression(
        eq, *[(batch,) + (4,) * (2 + d) for d, axes in flags], optimize="greedy"
    )


def contractions(jets, T, extended=False):
    g = np.asarray(jets[0], float)
    T = np.asarray(T, float)
    m = len(g)
    assert T.shape == g.shape == (m, 4, 4) and all(
        np.shape(jets[d]) == (m,) + (4,) * (2 + d) for d in range(5)
    )
    L = frame(g, T)
    dtype = np.longdouble if extended else np.float64
    z = [affine_pull(np.asarray(jets[d], dtype), np.asarray(L, dtype)) for d in range(5)]
    cache_arrays = {}

    def raised(key):
        if key not in cache_arrays:
            d, axes = key
            a = z[d]
            for i in axes:
                shape = [1] * a.ndim
                shape[1 + i] = 4
                a = a * np.diag(ETA).reshape(shape)
            cache_arrays[key] = a
        return cache_arrays[key]

    X = np.zeros((m, 6, 4, 4), np.longdouble)
    X[:, 0] = ETA
    ss = np.zeros((838, m), np.float64)
    abssum = np.zeros((m, 4, 4, 4), np.longdouble)
    # Per-row sums of powers, momenta and mixed components use the full symmetric tensor.
    for ix, (eq, flags, traced, w) in enumerate(catalogue()):
        if not flags:
            value = np.broadcast_to(ETA, (m, 4, 4))
        else:
            op = expression(eq, tuple(flags), m)
            value = op(*(raised(k) for k in flags))
            if traced:
                value = value[:, None, None] * ETA
            else:
                value = (value + value.swapaxes(1, 2)) / 2
        ss[ix] = np.asarray((value**2).sum(axis=(1, 2)), float)
        for j, c in enumerate(w):
            if c:
                contrib = np.asarray(value, np.longdouble) * c
                if j != 0:
                    X[:, j] += contrib
                abssum[:, j] += abs(contrib)
    X[:, 4] = affine_pull(T, L)
    tr = np.einsum("nij,ij->n", X[:, 4], ETA)
    X[:, 5] = tr[:, None, None] * ETA
    return X, ss, abssum, L


def evaluate(jets, T):
    """Six covariant tensors in the original coordinate basis, shape [points,6,4,4]."""
    X, _, _, L = contractions(jets, T)
    inv = np.linalg.inv(L)
    return inv.swapaxes(1, 2)[:, None] @ X @ inv[:, None]
