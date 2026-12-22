"""Stitch a periodic Carpet output for a selected cubic grid."""
from initial import file_sha
import json
import re
from contextlib import ExitStack

import h5py
import numpy as np


UPPER = np.triu_indices(4)
SPATIAL = np.triu_indices(3)
METRIC = ("gxx", "gxy", "gxz", "gyy", "gyz", "gzz")
SHIFT = ("betax", "betay", "betaz")
MATTER = ("eTtt", "eTtx", "eTty", "eTtz", "eTxx", "eTxy", "eTxz", "eTyy", "eTyz", "eTzz")
CURV = ("kxx", "kxy", "kxz", "kyy", "kyz", "kzz")
DUST = ("rho", "prs", "eps", "u1", "u2", "u3", "V1", "V2", "V3")
CONSTRAINTS = ("H", "M1", "M2", "M3")
BOX = r"\(\[([-\d,]+)\]:\[([-\d,]+)\]:\[1,1,1\]"
REQUIRED = {
    **dict.fromkeys((*METRIC, *SHIFT, *CURV, "alp"), "ADMBASE"),
    **dict.fromkeys(MATTER, "TMUNUBASE"),
    **dict.fromkeys(DUST, "CT_DUST"),
    **dict.fromkeys(CONSTRAINTS, "ML_BSSN"),
}


def three(values):
    return np.fromstring(values, sep=",", dtype=int)


def zyx_slice(lo, hi, origin):
    return tuple(slice(a - o, b - o + 1) for a, b, o in zip(lo[::-1], hi[::-1], origin[::-1]))


def adm_metric(fields):
    gamma = np.empty(fields["alp"].shape + (3, 3))
    gamma[..., SPATIAL[0], SPATIAL[1]] = np.stack([fields[k] for k in METRIC], axis=-1)
    gamma[..., SPATIAL[1], SPATIAL[0]] = gamma[..., SPATIAL[0], SPATIAL[1]]
    beta = np.stack([fields[k] for k in SHIFT], axis=-1)
    beta_lower = np.einsum("...ij,...j->...i", gamma, beta)
    g = np.empty(fields["alp"].shape + (4, 4))
    g[..., 0, 0] = -fields["alp"] ** 2 + (beta * beta_lower).sum(-1)
    g[..., 0, 1:] = g[..., 1:, 0] = beta_lower
    g[..., 1:, 1:] = gamma
    return g, gamma


def convert_frame(raw, out, cosmological_constant, n, frame, paths, raw_hashes):
    nframes = 1
    if out.exists():
        raise FileExistsError(out)
    expected = {f"{thorn}::{name}".upper(): name for name, thorn in REQUIRED.items()}
    assert set(REQUIRED) <= paths.keys(), set(REQUIRED) - paths.keys()
    with h5py.File(paths["gxx"][0]) as f:
        structure = f["Parameters and Global Attributes/Grid Structure v5"][()].decode()
        first = next(ds for ds in f.values() if isinstance(ds, h5py.Dataset))
        nghost = first.attrs["cctk_nghostzones"]
        spacing = first.attrs["delta"]
        intercept = first.attrs["origin"] - spacing * first.attrs["iorigin"]
    regions = re.findall(
        r"region_t\(extent="
        + BOX
        + r"[^)]*\),outer_boundaries=\[\[([01,]+)\],\[([01,]+)\]\],map=0,processor=(-?\d+)\)",
        structure,
    )
    boxes = {
        int(rank): (three(lo), three(hi), np.stack([three(left), three(right)], axis=1).ravel())
        for lo, hi, left, right, rank in regions
    }
    outer_lo, outer_hi, _ = boxes.pop(-1)
    assert set(boxes) == set(range(4))
    physical_lo, physical_hi = outer_lo + nghost, outer_hi - nghost
    size = physical_hi - physical_lo + 1
    assert list(size) == [n, n, n]
    shape = tuple(size[::-1])
    ownership = np.zeros(shape, dtype=int)
    for lo, hi, _ in boxes.values():
        ownership[
            zyx_slice(np.maximum(lo, physical_lo), np.minimum(hi, physical_hi), physical_lo)
        ] += 1
    assert np.all(ownership == 1)

    result, layout, audit = {}, {}, {}
    times = np.full(nframes, np.nan)
    for name, source_files in paths.items():
        values = None
        seen = {}
        max_shared_error = max_periodic_error = 0.0
        physical_copies = stored_samples = nonfinite_periodic = nonfinite_shared = 0
        with ExitStack() as stack:
            sources = [stack.enter_context(h5py.File(path)) for path in source_files]
            for f in sources:
                assert (
                    f["Parameters and Global Attributes/Grid Structure v5"][()]
                    .decode()
                    .split("grid_times:")[0]
                    == structure.split("grid_times:")[0]
                )
            for key, ds in (
                (key, f[key]) for f in sources for key in f if f" it={frame} tl=0 rl=0 c=" in key
            ):
                if (
                    not isinstance(ds, h5py.Dataset)
                    or expected.get(key.split(" it=")[0].upper()) != name
                ):
                    continue
                match = re.fullmatch(r".+ it=(\d+) tl=0 rl=0 c=(\d+)", key)
                it, rank = map(int, match.groups())
                att = ds.attrs
                assert it == int(att["timestep"]) == frame
                it = 0
                assert (it, rank) not in seen
                seen[it, rank] = ds
                if np.isnan(times[it]):
                    times[it] = att["time"]
                assert times[it] == att["time"]
                assert np.all(att["ioffset"] == 0) and np.all(att["ioffsetdenom"] == 1)
                assert np.array_equal(att["cctk_nghostzones"], nghost) and np.array_equal(
                    att["delta"], spacing
                )
                assert ds.dtype.kind == "f" and ds.dtype.itemsize == 8
                start = att["iorigin"]
                end = start + ds.shape[::-1] - 1
                np.testing.assert_allclose(
                    att["origin"],
                    intercept + start * spacing,
                    rtol=0.0,
                    atol=16 * np.finfo(float).eps * max(1.0, max(abs(intercept))),
                )
                lo, hi, flags = boxes[rank]
                assert np.array_equal(att["cctk_bbox"], flags)
                assert np.array_equal(start, lo - (1 - flags[::2]) * nghost)
                assert np.array_equal(end, hi + (1 - flags[1::2]) * nghost)
                owned_lo, owned_hi = np.maximum(lo, physical_lo), np.minimum(hi, physical_hi)
                active = re.findall(BOX, att["active"].decode())
                shared_lo, shared_hi = np.maximum(start, physical_lo), np.minimum(end, physical_hi)
                assert (
                    len(active) == 1
                    and np.array_equal(three(active[0][0]), shared_lo)
                    and np.array_equal(three(active[0][1]), shared_hi)
                )
                if rank not in layout:
                    axes = [
                        np.arange(a, b + 1) for a, b in zip(start - physical_lo, end - physical_lo)
                    ]
                    periodic = np.ix_(*[axis % n for axis, n in zip(axes[::-1], size[::-1])])
                    layout[rank] = dict(
                        owned=zyx_slice(owned_lo, owned_hi, physical_lo),
                        local=zyx_slice(owned_lo, owned_hi, start),
                        shared=zyx_slice(shared_lo, shared_hi, physical_lo),
                        shared_local=zyx_slice(shared_lo, shared_hi, start),
                        periodic=periodic,
                        axes=axes,
                        meta=dict(
                            iorigin_xyz=start.tolist(),
                            origin_xyz=att["origin"].tolist(),
                            shape_zyx=list(ds.shape),
                            bbox=flags.tolist(),
                            active=att["active"].decode(),
                            owned_lo_xyz=owned_lo.tolist(),
                            owned_hi_xyz=owned_hi.tolist(),
                        ),
                    )
                else:
                    assert np.array_equal(layout[rank]["meta"]["iorigin_xyz"], start)
                    assert list(ds.shape) == layout[rank]["meta"]["shape_zyx"]
                if values is None:
                    values = np.empty((nframes, *shape), dtype=ds.dtype)
                sl = layout[rank]
                values[(it, *sl["owned"])] = ds[sl["local"]]
            assert (
                set(seen) == {(it, rank) for it in range(nframes) for rank in boxes}
                and np.isfinite(values).all()
            ), name
            for (it, rank), node in seen.items():
                ds = node[...]
                sl = layout[rank]
                shared = ds[sl["shared_local"]]
                shared_diff = np.abs(shared - values[(it, *sl["shared"])])
                nonfinite_shared += int((~np.isfinite(shared_diff)).sum())
                max_shared_error = max(
                    max_shared_error,
                    float(np.max(shared_diff[np.isfinite(shared_diff)], initial=0)),
                )
                diff = np.abs(ds - values[it][sl["periodic"]])
                nonfinite_periodic += int((~np.isfinite(diff)).sum())
                max_periodic_error = max(
                    max_periodic_error, float(np.max(diff[np.isfinite(diff)], initial=0))
                )
                physical_copies += shared.size
                stored_samples += ds.size
        result[name] = values
        audit[name] = dict(
            physical_overlap_max_abs=max_shared_error,
            all_finite_copies_with_periodic_max_abs=max_periodic_error,
            physical_overlap_nonfinite=nonfinite_shared,
            all_periodic_copies_nonfinite=nonfinite_periodic,
            redundant_physical_copies=physical_copies - values.size,
            stored_samples=stored_samples,
            physical_max_abs=float(np.abs(values).max()),
            source_files=[p.name for p in source_files],
        )

    # A symmetric initial perturbation alone cannot detect an x/z transpose.
    code_test = np.zeros(shape, dtype=int)
    for sl in layout.values():
        xx, yy, zz = np.meshgrid(*sl["axes"], indexing="ij")
        code_test[sl["owned"]] = (xx + 100 * yy + 10000 * zz).T[sl["local"]]
    zz, yy, xx = np.indices(shape)
    assert np.array_equal(code_test, xx + 100 * yy + 10000 * zz)
    g, gamma = adm_metric(result)
    assert np.all(np.diff(times) > 0)
    eig = np.linalg.eigvalsh(g)
    assert (eig[..., 0] < 0).all() and (eig[..., 1:] > 0).all()
    assert (np.linalg.eigvalsh(gamma) > 0).all() and (result["rho"] > 0).all()
    lapse_deviation = float(np.abs(result["alp"] - 1).max())
    shift_deviation = max(float(np.abs(result[k]).max()) for k in SHIFT)
    assert (
        lapse_deviation <= 128 * np.finfo(float).eps
        and shift_deviation <= 128 * np.finfo(float).eps
    )
    assert (result["prs"] == 0).all()
    ui = np.stack([result[k] for k in ("u1", "u2", "u3")], axis=-1)
    ui_upper = np.linalg.solve(gamma, ui[..., None])[..., 0]
    lapse = result["alp"]
    beta = np.stack([result[k] for k in SHIFT], axis=-1)
    w = np.sqrt(1.0 + (ui * ui_upper).sum(-1))
    u0 = (beta * ui).sum(-1) - lapse * w
    ucov = np.concatenate([u0[..., None], ui], axis=-1)
    ut = w / lapse
    upr = np.concatenate([ut[..., None], ui_upper - ut[..., None] * beta], axis=-1)
    normalization_error = float(np.abs((ucov * upr).sum(-1) + 1).max())
    transport = np.stack([result[k] for k in ("V1", "V2", "V3")], axis=-1)
    transport_error = float(np.abs(upr[..., 1:] / ut[..., None] - transport).max())
    tensor = result["rho"][..., None] * ucov[..., UPPER[0]] * ucov[..., UPPER[1]]
    result["g"] = g[..., UPPER[0], UPPER[1]]
    result["T_matter"] = tensor
    effective = tensor - cosmological_constant / (8 * np.pi) * result["g"]
    result["T_effective_solver"] = np.stack([result[k] for k in MATTER], axis=-1)
    errors = np.abs(effective - result["T_effective_solver"])
    term_scale = np.abs(tensor) + np.abs(cosmological_constant / (8 * np.pi) * result["g"])
    tensor_ok = bool(
        (errors <= 128 * np.finfo(float).eps * np.maximum(term_scale, np.finfo(float).tiny)).all()
    )
    metric_ok = normalization_error < 1.0e-12 and transport_error < 1.0e-12
    axes = {
        axis: intercept[d] + np.arange(physical_lo[d], physical_hi[d] + 1) * spacing[d]
        for d, axis in enumerate("xyz")
    }
    result.update(
        component_order=np.array([f"{i}{j}" for i, j in zip(*UPPER)], dtype="S2"),
        time=times,
        iteration=np.array([frame]),
        **axes,
    )
    out.mkdir(parents=True, exist_ok=False)
    with h5py.File(out / "global_fields.h5", "x") as f:
        for name, data in result.items():
            chunks = (1, min(n, 16), min(n, 32), min(n, 32), 1) if data.ndim == 5 else None
            f.create_dataset(
                name, data=data, chunks=chunks, compression="gzip", compression_opts=1, shuffle=True
            )
        f.attrs["axis_order"] = "time,z,y,x,component"
        f.attrs["T_matter"] = "covariant dust stress only, rho * u_mu * u_nu"
        f.attrs["T_effective_solver"] = "stored TmunuBase, dust plus cosmological term"
        f.attrs["Lambda"] = cosmological_constant
    with h5py.File(out / "global_fields.h5") as f:
        assert set(f.keys()) == set(result)
        for name, data in result.items():
            assert f[name].dtype == data.dtype and np.array_equal(f[name][...], data), name
    report = dict(
        times=times.tolist(),
        field_axis_order="t,z,y,x",
        tensor_axis_order="t,z,y,x,component",
        coordinates={axis: val.tolist() for axis, val in axes.items()},
        spacing_xyz=spacing.tolist(),
        component_order=result["component_order"].astype(str).tolist(),
        geometry={str(k): v["meta"] for k, v in layout.items()},
        total_unique_nodes_per_frame=int(np.prod(size)),
        all_node_owner_counts=[int(ownership.min()), int(ownership.max())],
        coordinate_code_test=True,
        signature_negative_positive=[1, 3],
        spacetime_points=int(np.prod(g.shape[:-2])),
        timelike_u_normalization_max_abs=normalization_error,
        transport_velocity_max_abs_error=transport_error,
        effective_vs_solver_max_abs_by_component=errors.max(axis=(0, 1, 2, 3)).tolist(),
        effective_solver_agreement=tensor_ok,
        lambda_in_solver=cosmological_constant,
        lapse_deviation_from_unity=lapse_deviation,
        shift_max_abs=shift_deviation,
        pure_dust_pressure_max_abs=float(np.abs(result["prs"]).max()),
        specific_internal_energy_min_max=[float(result["eps"].min()), float(result["eps"].max())],
        actual_time_steps=np.diff(times).tolist(),
        source_sha256=raw_hashes,
        full_grid_structure=structure,
        raw_fields=audit,
    )
    with (out / "stitch_audit.json").open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    assert (
        tensor_ok and metric_ok
    ), "See effective stress and four-velocity residuals in stitch_audit.json"
    print(
        f"{len(paths)} fields, {nframes} frames, {np.prod(size)} unique nodes, max tensor difference {errors.max():.5g}"
    )


def metadata(raw, nf):
    expected = {f"{thorn}::{name}".upper(): name for name, thorn in REQUIRED.items()}
    paths = {}
    hashes = {}
    for p in sorted(raw.glob("*.xyz.h5")):
        with h5py.File(p) as f:
            names = {k.split(" it=")[0].upper() for k in f if " it=" in k}
        for k in names & expected.keys():
            paths.setdefault(expected[k], []).append(p)
        if names & expected.keys():
            hashes[p.name] = file_sha(p)
    assert set(paths) == set(REQUIRED)
    return paths, hashes


def link_times(out, n, nf):
    coords = {"x", "y", "z", "component_order"}
    dest = out / "fields"
    dest.mkdir(exist_ok=False)
    with h5py.File(out / "frames/it000/global_fields.h5") as ex, h5py.File(
        dest / "global_fields.h5", "x", libver="latest"
    ) as f:
        keys = list(ex)
        for k, v in ex.attrs.items():
            f.attrs[k] = v
        for name in keys:
            ds = ex[name]
            if name in coords:
                f.create_dataset(name, data=ds[...])
                continue
            assert ds.shape[0] == 1
            layout = h5py.VirtualLayout((nf, *ds.shape[1:]), dtype=ds.dtype)
            for j in range(nf):
                source = h5py.VirtualSource(
                    f"../frames/it{j:03d}/global_fields.h5", name, shape=ds.shape
                )
                layout[j, ...] = source[0, ...]
            f.create_virtual_dataset(name, layout)
    with h5py.File(dest / "global_fields.h5") as f:
        np.testing.assert_allclose(
            f["time"][:], 1.0001679082623354 + np.arange(nf) * 0.6 / n, rtol=0, atol=2e-14
        )
        np.testing.assert_array_equal(f["iteration"][:], np.arange(nf))


def collect(out, n, frames):
    """Stitch four MPI partitions and index the field datasets by time."""
    raw = out / "raw"
    paths, hashes = metadata(raw, frames)
    for frame in range(frames):
        convert_frame(
            raw, out / "frames" / f"it{frame:03d}", 1.0382472679573122e-7, n, frame, paths, hashes
        )
    link_times(out, n, frames)
    return out / "fields" / "global_fields.h5"
