"""Spectral spatial derivatives and five-frame time derivatives of the metric."""
import gzip
import json
from fractions import Fraction
from itertools import combinations, combinations_with_replacement, product
import h5py
import numpy as np
from scipy.fft import rfft, irfft, rfftfreq
from scipy.sparse import coo_matrix

PAIRS = list(combinations_with_replacement(range(4), 2))
OFF = np.array([q for q in product(range(-2, 3), repeat=4) if np.count_nonzero(q) <= 2])
CENTER = np.flatnonzero((OFF == 0).all(axis=1)).item()


def unpack(x):
    """Expand the independent metric or derivative components to a symmetric 4x4."""
    shape = (len(x), 4, 4) + x.shape[2:]
    out = np.empty(shape, dtype=x.dtype)
    for pos, (i, j) in enumerate(PAIRS):
        out[:, i, j] = out[:, j, i] = x[:, pos]
    return out


def jets(fields, offsets, h, order):
    """Derivative slots follow metric slots; pair differences cancel the common field."""
    rows = {tuple(q): n for n, q in enumerate(offsets)}
    center = fields[:, rows[(0, 0, 0, 0)]]
    shift = np.eye(4, dtype=int)
    first = np.empty((len(fields), 10, 4))
    second = np.empty((len(fields), 10, 4, 4))
    if order == 2:
        odd = {1: 1 / 2}
        even = {1: 1}
    elif order == 4:
        odd = {1: 2 / 3, 2: -1 / 12}
        even = {1: 4 / 3, 2: -1 / 12}
    else:
        raise ValueError(order)

    def val(q):
        return fields[:, rows[tuple(q)]]

    for a in range(4):
        first[:, :, a] = (
            sum(w * (val(k * shift[a]) - val(-k * shift[a])) for k, w in odd.items()) / h
        )
        second[:, :, a, a] = sum(
            w * ((val(k * shift[a]) - center) + (val(-k * shift[a]) - center))
            for k, w in even.items()
        ) / (h * h)
    for a, b in combinations(range(4), 2):
        cross = np.zeros_like(center)
        for i, wi in odd.items():
            for j, wj in odd.items():
                s, t = i * shift[a], j * shift[b]
                cross += wi * wj * ((val(s + t) - val(-s + t)) - (val(s - t) - val(-s - t)))
        second[:, :, a, b] = second[:, :, b, a] = cross / (h * h)
    return first, second


class PolynomialLibrary:
    def __init__(self, directory):
        with gzip.open(directory / "poly_terms.json.gz", "rt") as stream:
            raw = json.load(stream)
        self.atoms = raw["atoms"]
        monomials = raw["monomials"]
        self.indices = np.full(
            (len(monomials), max(map(len, monomials))), len(self.atoms), dtype=np.int32
        )
        for i, monomial in enumerate(monomials):
            self.indices[i, : len(monomial)] = monomial
        # Keep the frozen order of the 731 independent component polynomials.
        self.columns = len(raw["columns"])
        assert len(raw["columns"]) == self.columns == 731
        rows, cols, weights = [], [], []
        for j, column in enumerate(raw["columns"]):
            for row, monomial, n, d in column:
                rows.append(j * 10 + row)
                cols.append(monomial)
                weights.append(n / d)
        self.coefficients = coo_matrix(
            (weights, (rows, cols)), shape=(10 * self.columns, len(monomials))
        ).tocsr()

    def evaluate(self, arrays, batch=8):
        n = len(arrays["g"])
        out = np.empty((n, 10, self.columns))
        for start in range(0, n, batch):
            end = min(n, start + batch)
            values = np.ones((len(self.atoms) + 1, end - start))
            for a, atom in enumerate(self.atoms):
                values[a] = arrays[atom["kind"]][(slice(start, end), *atom["idx"])]
            products = np.ones((len(self.indices), end - start))
            for slots in self.indices.T:
                products *= values[slots]
            out[start:end] = (
                (self.coefficients @ products)
                .reshape(self.columns, 10, end - start)
                .transpose(2, 1, 0)
            )
        return out


def axis_derivative(v, coord, delta, degree):
    axis = 2 - coord
    n = v.shape[axis]
    base = np.take(v, [0], axis=axis)
    freq = rfft(v - base, axis=axis, workers=1)
    kernel = (2j * np.pi * rfftfreq(n, delta)) ** degree
    if degree == 1 and n % 2 == 0:
        kernel[-1] = 0
    shape = [1] * v.ndim
    shape[axis] = len(kernel)
    return irfft(freq * kernel.reshape(shape), n=n, axis=axis, workers=1)


def compute(path, meta, n):
    h = n
    stride = time_stride = 1
    method = "spectral"
    rows = []
    with h5py.File(path, "r", rdcc_nbytes=1048576) as f:
        nt = 5 * (n // 16) + 1
        assert f["g"].shape == f["T_matter"].shape == (nt, n, n, n, 10)
        axes = [f["time"][::time_stride]] + [f[k][::stride] for k in ("x", "y", "z")]
        spacing = np.array([a[1] - a[0] for a in axes])
        for a, delta in zip(axes, spacing):
            np.testing.assert_allclose(np.diff(a), delta, atol=8e-15, rtol=1e-14)

        def read(field, frame, component):
            v = f[field][frame, ::stride, ::stride, ::stride, component]
            return v

        for c in (2, 3):
            mask = meta["time16"] == c
            idx = meta["idx16"][mask] * (h // 16)
            frame = c * (n // 16)
            pt = tuple(idx.T)
            np.testing.assert_array_equal(
                np.stack([axes[ax][idx[:, 3 - ax]] for ax in (1, 2, 3)], axis=-1), meta["xyz"][mask]
            )
            np.testing.assert_allclose(f["time"][frame], meta["time"][mask], atol=5e-15, rtol=0)
            pkt = np.empty((len(idx), len(OFF), 10))
            T = np.empty((len(idx), 10))
            dg_space = np.empty((len(idx), 10, 3))
            d2_space = np.empty((len(idx), 10, 3, 3))
            mixed = np.empty((len(idx), 10, 3))
            for component in range(10):
                T[:, component] = read("T_matter", frame, component)[pt]
                for dt in (1, -1, 2, -2, 0):
                    v = read("g", frame + dt * time_stride, component)
                    for j in np.flatnonzero(OFF[:, 0] == dt):
                        offset = (idx + OFF[j, :0:-1]) % h
                        pkt[:, j, component] = v[tuple(offset.T)]
                    if method == "spectral":
                        if dt in (1, 2):
                            plus = v
                        elif dt == -1:
                            dgdt = (2 / 3) * (plus - v)
                            del plus
                        elif dt == -2:
                            dgdt -= (1 / 12) * (plus - v)
                            dgdt /= spacing[0]
                            del plus
                        else:
                            for i in range(3):
                                grad = axis_derivative(v, i, spacing[i + 1], 1)
                                dg_space[:, component, i] = grad[pt]
                                d2_space[:, component, i, i] = axis_derivative(
                                    v, i, spacing[i + 1], 2
                                )[pt]
                                mixed[:, component, i] = axis_derivative(
                                    dgdt, i, spacing[i + 1], 1
                                )[pt]
                                for j in range(i + 1, 3):
                                    d2_space[:, component, i, j] = d2_space[
                                        :, component, j, i
                                    ] = axis_derivative(grad, j, spacing[j + 1], 1)[pt]
                            del grad, dgdt
                    del v
            assert np.isfinite(pkt).all() and np.isfinite(T).all()
            eig = np.linalg.eigvalsh(unpack(pkt.reshape(-1, 10)))
            assert np.all(eig[:, 0] < 0) and np.all(eig[:, 1] > 0)
            d, dd = jets(pkt, OFF, 1.0, 4)
            d /= spacing
            dd /= np.outer(spacing, spacing)
            if method == "spectral":
                d[..., 1:] = dg_space
                dd[..., 1:, 1:] = d2_space
                dd[..., 0, 1:] = dd[..., 1:, 0] = mixed
            rows.append((unpack(pkt[:, CENTER]), unpack(T), unpack(d), unpack(dd)))

    return tuple(map(np.concatenate, zip(*rows)))


def design(path, meta, n, operators):
    g, T, d, dd = compute(path, meta, n)
    library = PolynomialLibrary(operators)
    X = library.evaluate(dict(g=g, gi=np.linalg.inv(g), dg=d, ddg=dd, T=T))
    basis = np.zeros((731, 4))
    for j, entries in enumerate(json.loads((operators / "second.json").read_bytes())):
        for i, q in entries:
            basis[i, j] = float(Fraction(q))
    assert np.linalg.matrix_rank(basis) == 4
    comp = (X @ (basis * np.array([0.25, 1.0, -1.0, 1.0]))).transpose(0, 2, 1)
    D = np.empty((384, 4, 4, 4))
    ii, jj = np.triu_indices(4)
    D[..., ii, jj] = D[..., jj, ii] = comp
    np.testing.assert_allclose(D[:, 1], g, rtol=1e-14, atol=1e-24)
    np.testing.assert_allclose(-D[:, 2], T, rtol=1e-14, atol=1e-24)
    g, T = D[:, 1], -D[:, 2]
    inv = np.linalg.inv(g)
    v = inv @ T[..., 0, None]
    norm = -v.swapaxes(-2, -1) @ g @ v
    u = v / np.sqrt(norm) * np.sign(v[..., 0:1, :])
    L = np.linalg.cholesky(inv + 2 * u @ u.swapaxes(-2, -1))
    return np.moveaxis((L.swapaxes(-2, -1)[:, None] @ D @ L[:, None]).reshape(384, 4, 16), 1, 2)
