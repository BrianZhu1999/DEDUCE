"""Stream ordinary time/space derivatives of the actual covariant metric through total order four."""
from pathlib import Path
from fractions import Fraction
from itertools import product
from math import factorial
import time
from contractions import contractions
import numpy as np
import h5py
from scipy.fft import rfft, irfft, rfftfreq

MULTI = tuple(
    sorted((m for m in product(range(5), repeat=4) if sum(m) <= 4), key=lambda m: (sum(m), m))
)
INDEX = {m: i for i, m in enumerate(MULTI)}
IJ = tuple(zip(*np.triu_indices(4)))
# Numerators on offsets -3 through +3. Four centered stencils, each accurate through h^4.
NUM = np.array(
    [
        [0, 1, -8, 0, 8, -1, 0],
        [0, -1, 16, -30, 16, -1, 0],
        [1, -8, 13, 0, -13, 8, -1],
        [-1, 12, -39, 56, -39, 12, -1],
    ]
)
DEN = (12, 12, 8, 6)


def weight_audit():
    details = {}
    for i, (numer, den) in enumerate(zip(NUM, DEN), 1):
        moment = [
            sum(Fraction(int(w) * k**s, den * factorial(s)) for k, w in zip(range(-3, 4), numer))
            for s in range(i + 5)
        ]
        assert moment[: i + 4] == [int(m == i) for m in range(i + 4)] and moment[-1]
        details[i] = dict(
            numerator=numer.tolist(),
            denominator=den,
            leading_coefficient=str(moment[-1]),
            derivative_at_leading_error=i + 4,
        )
    return details


def axis_derivative(v, xyz, delta, degree):
    # Odd derivatives annihilate the Nyquist mode.
    axis = 2 - xyz
    n = v.shape[axis]
    if not v.any():
        return v
    freq = rfft(v - np.take(v, [0], axis=axis), axis=axis, workers=1)
    kernel = (2j * np.pi * rfftfreq(n, delta)) ** degree
    if degree % 2 and n % 2 == 0:
        kernel[-1] = 0
    shape = [1] * v.ndim
    shape[axis] = len(kernel)
    freq *= kernel.reshape(shape)
    return irfft(freq, n=n, axis=axis, workers=1)


def component_jets(read_frame, center, points_zyx, spacing):
    delta_t, *delta_space = spacing
    v0 = read_frame(center)
    assert len(v0.shape) == 3 and np.isfinite(v0).all()
    out = np.empty((len(points_zyx), len(MULTI)))
    time_volumes = [np.zeros_like(v0) for _ in range(4)]
    for k in (-3, -2, -1, 1, 2, 3):
        delta = read_frame(center + k) - v0
        assert np.isfinite(delta).all()
        for j, w in enumerate(NUM[:, k + 3]):
            if w:
                time_volumes[j] += w * delta
    del delta
    points = tuple(np.asarray(points_zyx).T)
    for i, vol in enumerate([v0, *time_volumes]):
        if i:
            vol /= DEN[i - 1] * delta_t**i

        def descend(value, xyz, remaining, orders):
            if xyz == 3:
                out[:, INDEX[(i, *orders)]] = value[points]
                return
            descend(value, xyz + 1, remaining, orders + (0,))
            for degree in range(1, remaining + 1):
                v = axis_derivative(value, xyz, delta_space[xyz], degree)
                descend(v, xyz + 1, remaining - degree, orders + (degree,))

        descend(vol, 0, 4 - i, ())
    return out


def unpack(data, rows=slice(None), max_order=4):
    """Return g, dg, ... in axis order (points, tensor_i, tensor_j, derivative axes...)."""
    a = data["packed"][rows]
    if a.ndim == 2:
        a = a[None, ...]
    np.testing.assert_array_equal(data["multi"], MULTI)
    tensors = []
    for k in range(max_order + 1):
        t = np.empty((len(a), 4, 4) + (4,) * k, dtype=a.dtype)
        for der in product(range(4), repeat=k):
            idx = INDEX[tuple(der.count(i) for i in range(4))]
            for c, (i, j) in enumerate(IJ):
                t[(slice(None), i, j, *der)] = t[(slice(None), j, i, *der)] = a[:, idx, c]
        tensors.append(t)
    return tensors


def grid_metadata(n, path):
    with h5py.File(path, "r") as f:
        t = f["time"][:]
        h = (t[-1] - t[0]) / (len(t) - 1)
        centers = np.array((2, 3)) * (n // 16)
        assert f.attrs["axis_order"] == "time,z,y,x,component"
        assert list(f["component_order"][:]) == [f"{i}{j}".encode() for i, j in IJ]
        assert f["g"].shape == f["T_matter"].shape == (5 * n // 16 + 1, n, n, n, 10)
        axes = [f[k][:] for k in ("x", "y", "z")]
        dx = np.array([a[1] - a[0] for a in axes])
        for a, d in zip(axes, dx):
            np.testing.assert_array_equal(np.diff(a), np.full(n - 1, d))
            np.testing.assert_equal(n * d, 1821)
        np.testing.assert_allclose(np.diff(t), h, atol=2e-15, rtol=0)
        np.testing.assert_array_equal(f["iteration"][:], np.arange(len(t)))
        return dict(
            grid=n,
            path=str(path),
            frames=len(t),
            centers=centers.tolist(),
            time=t.tolist(),
            valid_seven_frame=all((centers >= 3) & (centers + 3 < len(t))),
            dt=h,
            dx=dx.tolist(),
            axes=[a.tolist() for a in axes],
            index_bytes=path.stat().st_size,
            virtual=bool(f["g"].is_virtual),
        )


def design(path, meta, n, operators):
    grid = grid_metadata(n, path)
    assert grid["valid_seven_frame"]
    weight_audit()
    count = 0
    readtime = 0.0
    derivtime = 0.0
    packed = np.empty((384, len(MULTI), 10))
    T = np.empty((384, 4, 4))
    with h5py.File(path, "r", rdcc_nbytes=1 << 20) as f:
        for m in (2, 3):
            choose = meta["time16"] == m
            coords = meta["idx16"][choose] * (n // 16)
            f0 = m * (n // 16)
            axes = grid["axes"]
            xyz = np.column_stack([np.array(axes[j])[coords[:, 2 - j]] for j in range(3)])
            np.testing.assert_array_equal(xyz, meta["xyz"][choose])
            np.testing.assert_allclose(meta["time"][choose], grid["time"][f0], rtol=0, atol=5e-15)
            for c, (i, j) in enumerate(IJ):

                def read(key, k):
                    nonlocal count, readtime
                    start = time.perf_counter()
                    volume = f[key][k, ..., c]
                    count += volume.nbytes
                    readtime += time.perf_counter() - start
                    return volume

                values = read("T_matter", f0)[tuple(coords.T)]
                T[choose, i, j] = T[choose, j, i] = values
                start = time.perf_counter()
                prev = readtime
                packed[choose, :, c] = component_jets(
                    lambda k: read("g", k), f0, coords, [grid["dt"], *grid["dx"]]
                )
                derivtime += time.perf_counter() - start - (readtime - prev)
    assert np.isfinite(packed).all() and np.isfinite(T).all()
    data = dict(packed=packed, multi=np.asarray(MULTI, dtype=int), T=T, **meta)

    cols = []
    for ix in range(0, len(T), 16):
        rows = slice(ix, ix + 16)
        Y, _, _, _ = contractions(unpack(data, rows), T[rows], extended=True)
        cols.append(Y.reshape(len(Y), 6, 16).transpose(0, 2, 1).astype(np.float64))
    return np.concatenate(cols)
