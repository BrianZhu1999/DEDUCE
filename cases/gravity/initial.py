"""Trace-preserving periodic York correction to K at fixed geometry, followed by the dust Hamiltonian equation."""
import hashlib
import json
import platform
import resource
import time
from pathlib import Path

import h5py
import numpy as np

GRIDS = (16, 32, 64, 128)


def file_sha(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
        return h.hexdigest()


directions = range(3)
einsum = np.einsum


def read_initial(source):
    with h5py.File(source, "r") as f:
        assert f.attrs["axis_order"] == "time,z,y,x,component"
        assert f["component_order"].asstr()[...].tolist() == [
            "00",
            "01",
            "02",
            "03",
            "11",
            "12",
            "13",
            "22",
            "23",
            "33",
        ]
        shape = f["rho"][0].shape
        assert shape[0] in GRIDS and shape == (shape[0],) * 3
        g = np.empty((*shape, 3, 3))
        k = np.empty_like(g)
        for col, (i, j) in enumerate(zip(*np.triu_indices(3)), start=4):
            g[..., i, j] = g[..., j, i] = f["g"][0, ..., col]
            k[..., i, j] = k[..., j, i] = f["k" + "xyz"[i] + "xyz"[j]][0]
        v = np.stack([f["V" + str(i)][0] for i in (1, 2, 3)], axis=-1)
        assert np.all(v == 0) and np.all(f["alp"][0] == 1.0)
        assert all(np.all(f["beta" + c][0] == 0.0) for c in "xyz")
        out = dict(
            gamma=g,
            Kij=k,
            rho=f["rho"][0],
            velocity=v,
            time=f["time"][0],
            Lambda=f.attrs["Lambda"],
            kappa=8 * np.pi,
        )
        for c in "xyz":
            out[c] = f[c][:]
        return out


class Geometry:
    def __init__(self, gamma, xyz):
        self.g = gamma
        self.inv = np.linalg.inv(gamma)
        waves = []
        for pos, coords in enumerate(xyz):
            delta = np.diff(coords)
            np.testing.assert_allclose(delta, delta[0], atol=0, rtol=1e-12)
            wave = 2 * np.pi * np.fft.fftfreq(coords.size, d=delta[0])
            # The real periodic first-derivative matrix annihilates the Nyquist cosine.
            wave[coords.size // 2] = 0.0
            waves.append(wave)
        kz, ky, kx = np.meshgrid(waves[2], waves[1], waves[0], indexing="ij")
        self.waves = np.stack([kx, ky, kz], axis=-1)
        self.wave2 = np.sum(self.waves**2, axis=-1)
        self.inverse_wave2 = np.divide(
            1.0, self.wave2, out=np.zeros_like(self.wave2), where=self.wave2 != 0.0
        )
        self.dg = np.stack([self.diff(gamma, d) for d in directions], axis=-3)
        self.chris = self.connection(self.dg)
        self.trace_chris = einsum("...jji->...i", self.chris)
        # Contract full curvature after differentiating the connection with the inverse-metric product rule.
        dtrace = np.empty_like(gamma)
        div_chris = np.zeros_like(gamma)
        for d in directions:
            d_lower = self.connection(self.diff(self.dg, d))
            connection_derivative = d_lower - einsum(
                "...ma,...ab,...bij->...mij", self.inv, self.dg[..., d, :, :], self.chris
            )
            div_chris += connection_derivative[..., d, :, :]
            dtrace[..., d, :] = einsum("...kki->...i", connection_derivative)
        ricci = div_chris - dtrace + einsum("...m,...mij->...ij", self.trace_chris, self.chris)
        ricci -= einsum("...klj,...lki->...ij", self.chris, self.chris)
        self.ricci_scalar = einsum("...ij,...ij->...", self.inv, ricci)

    def diff(self, field, d):
        axis = 2 - d
        shape = [1] * field.ndim
        shape[axis] = field.shape[axis]
        wave = (
            self.waves[0, 0, :, 0]
            if d == 0
            else (self.waves[0, :, 0, 1] if d == 1 else self.waves[:, 0, 0, 2])
        )
        spectrum = np.fft.fft(field, axis=axis)
        return np.fft.ifft(spectrum * (1j * wave.reshape(shape)), axis=axis).real

    def connection(self, dg):
        # dg[...,i,j,k] = partial_i g_jk.
        lower = (np.moveaxis(dg, -3, -2) + dg.swapaxes(-3, -1) - dg) * 0.5
        return einsum("...im,...mjk->...ijk", self.inv, lower)

    def longitudinal(self, w):
        derivative = np.stack([self.diff(w, d) for d in directions], axis=-2)
        strain = derivative @ self.g
        lie_g = strain + strain.swapaxes(-1, -2) + einsum("...d,...dij->...ij", w, self.dg)
        return lie_g - self.g * (einsum("...ij,...ij->...", self.inv, lie_g) / 3)[..., None, None]

    def momentum_lower(self, k):
        # D^j K_ji - D_i K; metric compatibility keeps differentiated inputs covariant.
        derivative = np.stack([self.diff(k, d) for d in directions], axis=-3)
        christoffel_k = einsum("...mij,...ml->...ijl", self.chris, k)
        cov = derivative - christoffel_k - christoffel_k.swapaxes(-1, -2)
        return einsum("...ij,...ijl->...l", self.inv, cov) - einsum(
            "...ij,...lij->...l", self.inv, cov
        )

    def physical_rms(self, cov):
        return float(np.sqrt(np.mean(einsum("...i,...ij,...j->...", cov, self.inv, cov))))

    def vector_poisson_step(self, residual):
        # Invert minus the constant-background vector Laplacian on its range. Monitor the full residual.
        spec = np.fft.fftn(residual, axes=(0, 1, 2))
        longitudinal = (einsum("...i,...i->...", self.waves, spec) * self.inverse_wave2)[
            ..., None
        ] * self.waves
        return np.fft.ifftn(
            (spec - 0.25 * longitudinal) * self.inverse_wave2[..., None], axes=(0, 1, 2)
        ).real


def self_check():
    coords = np.arange(16) * 2 * np.pi / 16
    x = np.broadcast_to(coords[None, None, :], (16, 16, 16))
    phi = 0.012 * np.cos(x)
    g = np.exp(2 * phi)[..., None, None] * np.eye(3)
    conformal = Geometry(g, [coords] * 3)
    expected = np.exp(-2 * phi) * (4 * phi - 2 * (0.012 * np.sin(x)) ** 2)
    np.testing.assert_allclose(conformal.ricci_scalar, expected, atol=2.0e-13, rtol=0)
    flat = Geometry(np.broadcast_to(np.eye(3), g.shape), [coords] * 3)
    w = np.zeros((*x.shape, 3))
    w[..., 0] = np.sin(x)
    m = flat.momentum_lower(flat.longitudinal(w))
    np.testing.assert_allclose(m, -4 * w / 3, rtol=0, atol=2.0e-14)
    np.testing.assert_allclose(flat.vector_poisson_step(m), -w, rtol=0, atol=2.0e-14)


def solve(source, out):
    out.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    self_check()
    orig = read_initial(source)
    np.savez_compressed(out / "original.npz", **orig)
    g, k, rho = [orig[name] for name in ("gamma", "Kij", "rho")]
    geom = Geometry(g, [orig[c] for c in "xyz"])
    original_trace = einsum("...ij,...ij->...", geom.inv, k)
    residual0 = geom.momentum_lower(k)
    norm0 = geom.physical_rms(residual0)
    w = np.zeros_like(residual0)
    history = []
    max_updates = 40
    relative = 1.0e-9
    for step in range(max_updates + 1):
        correction = geom.longitudinal(w)
        full_k = k + correction
        m = geom.momentum_lower(full_k)
        residual = geom.physical_rms(m)
        amp = np.fft.fftn(m, axes=(0, 1, 2)) / np.prod(m.shape[:3])
        history.append(
            dict(
                step=step,
                M_physical_rms=residual,
                M_coordinate_maxabs=float(np.max(np.abs(m))),
                rms_ratio=residual / norm0,
                null_symbol_max_amplitude=float(np.abs(amp[geom.wave2 == 0.0]).max()),
            )
        )
        if residual <= relative * norm0 or step == max_updates:
            break
        w += geom.vector_poisson_step(m)
    if residual > relative * norm0:
        raise ArithmeticError("Momentum constraint iteration did not converge.")
    mixed = geom.inv @ full_k
    trace = np.trace(mixed, axis1=-2, axis2=-1)
    k_squared = einsum("...ij,...ji->...", mixed, mixed)
    k2term = trace**2 - k_squared
    rho_new = (geom.ricci_scalar + k2term - 2 * orig["Lambda"]) / (2 * orig["kappa"])
    assert np.all(rho_new > 0.0) and np.all(np.isfinite(full_k))
    np.testing.assert_allclose(trace, original_trace, rtol=3.0e-15, atol=1.0e-15)
    result = dict(orig, Kij=full_k, rho=rho_new)
    np.savez_compressed(out / "corrected.npz", **result)
    original_sq = einsum("...ij,...ji->...", geom.inv @ k, geom.inv @ k)
    h0 = (
        geom.ricci_scalar
        + original_trace**2
        - original_sq
        - 2 * orig["Lambda"]
        - 2 * orig["kappa"] * rho
    )
    hn = geom.ricci_scalar + k2term - 2 * orig["Lambda"] - 2 * orig["kappa"] * rho_new
    np.savez_compressed(
        out / "equations.npz",
        W_upper=w,
        deltaK_lower=correction,
        R3=geom.ricci_scalar,
        K_trace=trace,
        KijKij_corrected=k_squared,
        KijKij_original=original_sq,
        M_lower_original=residual0,
        M_lower_corrected=m,
        H_original=h0,
        H_corrected=hn,
    )
    summary = dict(
        iterations=history,
        target_relative=relative,
        max_updates=max_updates,
        converged=bool(residual <= relative * norm0),
        source=str(source),
        source_sha256=file_sha(source),
        rms_H_original=float(np.sqrt(np.mean(h0**2))),
        rms_H_corrected=float(np.sqrt(np.mean(hn**2))),
        max_abs_K_trace_change=float(np.max(np.abs(trace - original_trace))),
        axes="z,y,x,components in x,y,z",
        Nyquist_zero_symbol_count=int((geom.wave2 == 0).sum()),
        regularity="periodic trigonometric collocation, full physical domain",
        node_count=rho.size,
    )
    (out / "iteration.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out / "resources.json").write_text(
        json.dumps(
            dict(
                wall_seconds=time.perf_counter() - start,
                peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                numpy=np.__version__,
                h5py=h5py.__version__,
                python=platform.python_version(),
                host=platform.node(),
            ),
            indent=2,
        )
        + "\n"
    )
    print(
        summary["iterations"][-1],
        "converged",
        summary["converged"],
        "H0,Hnew",
        summary["rms_H_original"],
        summary["rms_H_corrected"],
    )


def pack(source, out, n):
    """Write the 16 grid components in the Fortran reader's little-endian layout."""
    with np.load(source) as d:
        coords = [d[c] for c in "xyz"]
        origin = [a[0] for a in coords]
        dx = [a[1] - a[0] for a in coords]
        assert all(len(a) == n and np.all(np.diff(a) == h) for a, h in zip(coords, dx))
        assert np.all(
            d["velocity"] == 0
        ), "only frozen comoving inputs; imported V^i and u_i both vanish"
        parts = (
            [d[k][..., i, j] for k in ("gamma", "Kij") for i, j in zip(*np.triu_indices(3))]
            + [d["rho"]]
            + [d["velocity"][..., j] for j in range(3)]
        )
        data = np.stack(parts).astype("<f8")
        assert data.shape == (16, n, n, n) and np.isfinite(data).all()
        with (out / "initial.bin").open("xb") as f:
            np.array(n, dtype="<i4").tofile(f)
            np.array([*origin, *dx], dtype="<f8").tofile(f)
            data.tofile(f)
        with (out / "initial.bin").open("rb") as f:
            assert np.fromfile(f, "<i4", 1)[0] == n
            assert np.array_equal(np.fromfile(f, "<f8", 6), [*origin, *dx])
            assert np.array_equal(np.fromfile(f, "<f8").reshape(data.shape), data)


def verify_import(source, fields):
    """Check the first evolved slice against the corrected initial conditions."""
    first = read_initial(fields)
    with np.load(source) as d:
        for axis in "xyz":
            np.testing.assert_array_equal(first[axis], d[axis])
        for field in ("gamma", "Kij", "rho", "velocity"):
            np.testing.assert_allclose(first[field], d[field], rtol=2e-12, atol=2e-16)
