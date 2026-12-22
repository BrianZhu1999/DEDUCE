"""Pointwise and weak regressions for scalar observations."""

import argparse
import contextlib
import itertools
import json
import math
import os
from pathlib import Path
import signal
import time

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "4"

import numpy as np
from scipy.linalg import qr
from scipy.signal import savgol_filter

CONFIG = json.loads(Path(__file__).with_name("transport_protocol.json").read_text(encoding="utf-8"))
EXPLICIT = CONFIG["explicit"]
WEAK = CONFIG["weak"]
ENSEMBLE = CONFIG["E-WSINDy"]
IMPLICIT = CONFIG["SINDy-PI"]


def save(path, record):
    path.write_text(json.dumps(record, indent=2, default=lambda x: x.item()) + "\n", encoding="utf-8")


def monomials(names, degree=3):
    out = [("1", ["Const", 1.0], ())]
    for d in range(1, degree + 1):
        for ix in itertools.combinations_with_replacement(range(len(names)), d):
            t = [names[ix[0]]]
            for k in ix[1:]:
                t = ["Mul", t, [names[k]]]
            out.append(("*".join(names[k] for k in ix), t, ix))
    return out


def multiindices(dim, order=4):
    return [a for a in itertools.product(range(order + 1), repeat=dim) if 0 < sum(a) <= order]


def deriv_ast(ex, mi, axes):
    out = ex
    for a, k in zip(axes, mi):
        if k:
            out = ["D" + a * k, out]
    return out


def derivative(a, coord, order, axis, periodic=False):
    a = np.asarray(a, float)
    if order == 0:
        return a
    dx = float(coord[1] - coord[0])
    if periodic:
        freq = 2j * np.pi * np.fft.fftfreq(len(coord), d=dx)
        shape = [1] * a.ndim
        shape[axis] = len(freq)
        return np.fft.ifft(np.fft.fft(a, axis=axis) * freq.reshape(shape) ** order, axis=axis).real
    width = min(11, len(coord) if len(coord) % 2 else len(coord) - 1)
    deg = min(8, width - 1)
    if order > deg:
        raise ValueError("Insufficient coordinate samples for derivative")
    return savgol_filter(a, width, deg, deriv=order, delta=dx, axis=axis, mode="interp")


def observed_expression(ex, fields):
    """Algebraic observed-state definitions supplied by the measurement protocol."""
    if len(ex) == 1:
        return fields[ex[0]]
    op = ex[0]
    rec = lambda e: observed_expression(e, fields)
    if op == "Const":
        return float(ex[1])
    if op == "Add":
        return rec(ex[1]) + rec(ex[2])
    if op == "Sub":
        return rec(ex[1]) - rec(ex[2])
    if op == "Mul":
        return rec(ex[1]) * rec(ex[2])
    if op == "Div":
        return rec(ex[1]) / rec(ex[2])
    if op == "Pow":
        return rec(ex[1]) ** ex[2]
    raise ValueError("Unsupported observed target expression: " + str(op))


def target_field(block, target):
    return observed_expression(target.get("expression", [target["field"]]), block["fields"])


def target_values(block, target):
    a = target_field(block, target)
    out = derivative(a, block["coords"]["t"], target.get("time_order", 1), 0, False)
    if target.get("multiplier"):
        out = out * block["fields"][target["multiplier"]]
    return out


def strong_block(block, meta, inputs, degree=3, maxderiv=4, max_rows=24000, seed=0):
    axes = meta["spatial_axes"]
    fields = block["fields"]
    shape = fields[inputs[0]].shape
    bounds = meta.get("boundary", {})
    sl = [slice(5, -5) if len(block["coords"]["t"]) > 12 else slice(None)]
    for ax in axes:
        sl.append(slice(None) if bounds.get(ax) == "periodic" else slice(5, -5))
    count = np.empty(shape)[tuple(sl)].size
    rng = np.random.default_rng(seed)
    rows = np.sort(rng.choice(count, min(count, max_rows), replace=False))
    take = lambda v: np.broadcast_to(v, shape)[tuple(sl)].ravel()[rows]
    mons = monomials(inputs, degree)
    vals = []
    names = []
    asts = []
    mvals = []
    for name, ex, ix in mons:
        v = np.ones(shape)
        for i in ix:
            v = v * fields[inputs[i]]
        mvals.append(v)
        vals.append(take(v))
        names.append(name)
        asts.append(ex)
    for mi in multiindices(len(axes), maxderiv):
        for n in inputs:
            v = fields[n]
            for i, k in enumerate(mi):
                if k:
                    v = derivative(
                        v, block["coords"][axes[i]], k, i + 1, bounds.get(axes[i]) == "periodic"
                    )
            dex = deriv_ast([n], mi, axes)
            dname = n + "_" + "".join(a * k for a, k in zip(axes, mi))
            for (mname, mex, ix), mv in zip(mons, mvals):
                vals.append(take(mv * v))
                names.append(dname if not ix else mname + "*" + dname)
                asts.append(dex if not ix else ["Mul", mex, dex])
    # Products of first derivatives are used uniformly for all field pairs and axes.
    first = []
    for n in inputs:
        for i, ax in enumerate(axes):
            first.append(
                (
                    n + "_" + ax,
                    ["D" + ax, [n]],
                    derivative(fields[n], block["coords"][ax], 1, i + 1, bounds.get(ax) == "periodic"),
                )
            )
    for i, (ni, ei, vi) in enumerate(first):
        for nj, ej, vj in first[i:]:
            for (mn, me, ix), mv in zip(mons, mvals):
                if len(ix) > 1:
                    continue
                vals.append(take(mv * vi * vj))
                names.append(mn + "*" + ni + "*" + nj)
                asts.append(["Mul", ei, ej] if not ix else ["Mul", me, ["Mul", ei, ej]])
    # Reciprocal known material fields are generic input transforms. Positivity
    # is checked from observations, and no target coefficient is supplied.
    for field in meta["fields"]:
        if field.get("role") != "observed_coefficient":
            continue
        name = field["name"]
        base = fields[name]
        if np.min(abs(base)) < 1e-10:
            raise ValueError("Reciprocal coefficient field crosses zero: " + name)
        for power in (1, 2):
            inv = base ** (-power)
            invast = ["Div", ["Const", 1.0], [name] if power == 1 else ["Pow", [name], power]]
            vals.append(take(inv))
            names.append(name + "^(-" + str(power) + ")")
            asts.append(invast)
            for mi in multiindices(len(axes), maxderiv):
                for n in inputs:
                    dv = fields[n]
                    for i, k in enumerate(mi):
                        if k:
                            dv = derivative(
                                dv, block["coords"][axes[i]], k, i + 1, bounds.get(axes[i]) == "periodic"
                            )
                    vals.append(take(inv * dv))
                    names.append(
                        name
                        + "^(-"
                        + str(power)
                        + ")*"
                        + n
                        + "_"
                        + "".join(a * k for a, k in zip(axes, mi))
                    )
                    asts.append(["Mul", invast, deriv_ast([n], mi, axes)])
            for i, (ni, ei, vi) in enumerate(first):
                for nj, ej, vj in first[i:]:
                    vals.append(take(inv * vi * vj))
                    names.append(name + "^(-" + str(power) + ")*" + ni + "*" + nj)
                    asts.append(["Mul", invast, ["Mul", ei, ej]])
    X = np.column_stack(vals)
    Y = np.column_stack([take(target_values(block, t)) for t in meta["targets"]])
    U = np.column_stack([take(fields[n]) for n in inputs])
    return X, Y, U, names, asts


def strong_features(blocks, meta, inputs, **kw):
    arrays = [
        strong_block(
            b,
            meta,
            inputs,
            seed=kw.get("seed", 0) + i * CONFIG["trajectory_seed_stride"],
            **{k: v for k, v in kw.items() if k != "seed"},
        )
        for i, b in enumerate(blocks)
    ]
    X, Y, U = [np.concatenate([x[i] for x in arrays]) for i in range(3)]
    names, asts = arrays[0][3], arrays[0][4]
    keep = admissible_columns(asts, meta)
    return X[:, keep], Y, U, [names[i] for i in keep], [asts[i] for i in keep]


def admissible_columns(asts, meta):
    return list(range(len(asts)))


def terms(c, asts, names, cutoff=1e-12):
    return [
        {"coefficient": float(v), "expression": e, "text": n}
        for v, e, n in zip(c, asts, names)
        if abs(v) > cutoff
    ]


def score(y, pred, k):
    mse = float(np.linalg.norm(pred - y) ** 2 / max(np.linalg.norm(y) ** 2, 1e-30))
    return mse + CONFIG["selection_penalty_per_term"] * k, mse


def weak_base(block, meta, inputs):
    fs = block["fields"]
    axes = meta["spatial_axes"]
    shape = fs[inputs[0]].shape
    vals = []
    names = []
    asts = []
    for name, ex, ix in monomials(inputs, 3)[1:]:
        val = np.ones(shape)
        for i in ix:
            val *= fs[inputs[i]]
        vals.append(val)
        names.append(name)
        asts.append(ex)
    # This generic extension uses every ordered field pair and every spatial axis.
    for a in inputs:
        for b in inputs:
            for i, axis in enumerate(axes):
                dv = derivative(
                    fs[b], block["coords"][axis], 1, i + 1, meta["boundary"].get(axis) == "periodic"
                )
                vals.append(fs[a] * dv)
                names.append(a + "*" + b + "_" + axis)
                asts.append(["Mul", [a], ["D" + axis, [b]]])
    for field in meta["fields"]:
        if field.get("role") != "observed_coefficient":
            continue
        a = field["name"]
        if np.min(abs(fs[a])) < 1e-10:
            raise ValueError("Reciprocal coefficient field crosses zero: " + a)
        inv = 1.0 / fs[a]
        ie = ["Div", ["Const", 1.0], [a]]
        vals.append(inv)
        names.append("1/" + a)
        asts.append(ie)
        for b in inputs:
            for i, axis in enumerate(axes):
                dv = derivative(
                    fs[b], block["coords"][axis], 1, i + 1, meta["boundary"].get(axis) == "periodic"
                )
                vals.append(inv * dv)
                names.append(b + "_" + axis + "/" + a)
                asts.append(["Mul", ie, ["D" + axis, [b]]])
    return vals, names, asts


def weights_for(lib, k, coordinates, orders):
    shape = [len(i) for i in lib.inds_k[k]]
    out = np.ones(shape)
    for axis, (co, ids, d) in enumerate(zip(coordinates, lib.inds_k[k], orders)):
        c = co[ids]
        h = (c[-1] - c[0]) / 2
        z = (c - (c[0] + c[-1]) / 2) / h
        w = lib._linear_weights(z, d, lib.p)
        w[0] = lib._left_weights(z[:1], z[1:2], d, lib.p)[0]
        w[-1] = lib._right_weights(z[-2:-1], z[-1:], d, lib.p)[0]
        sh = [1] * len(shape)
        sh[axis] = len(ids)
        out *= w.reshape(sh) * h ** (1 - d)
    return out


def weak_transform_batches(lib, raw, batch=8):
    """Same author integrals and windows, streamed by independent observables."""
    n = raw.shape[-1]
    nd = lib.num_derivatives
    result = np.empty((lib.K, 1 + n * (1 + nd)), dtype=float)
    for lo in range(0, n, batch):
        hi = min(n, lo + batch)
        chunk = raw[..., lo:hi]
        lib.fit(chunk)
        part = np.asarray(lib.transform(chunk))
        width = hi - lo
        result[:, 0] = part[:, 0]
        for layer in range(1 + nd):
            result[:, 1 + layer * n + lo : 1 + layer * n + hi] = part[
                :, 1 + layer * width : 1 + (layer + 1) * width
            ]
        # Author transform caches all window slices, which are no longer needed.
        lib.x_k = []
    lib.fit(raw)
    return result


def weak_features(blocks, meta, inputs, seed, K=WEAK["windows"]):
    allX = []
    allY = []
    records = []
    for bidx, block in enumerate(blocks):
        vals, names, asts = weak_base(block, meta, inputs)
        axes = meta["spatial_axes"]
        coords = [block["coords"][a] for a in axes] + [block["coords"]["t"]]
        if len(coords[-1]) == 1:
            # Constant auxiliary time: both sides have the same time integral.
            coords[-1] = np.linspace(0.0, 1.0, 9)
            vals = [np.repeat(x, 9, axis=0) for x in vals]
        raw = np.stack([np.moveaxis(a, 0, -1) for a in vals], axis=-1)
        grid = np.stack(np.meshgrid(*coords, indexing="ij"), axis=-1)
        np.random.seed(seed + CONFIG["trajectory_seed_stride"] * bidx)
        lib = ps.WeakPDELibrary(
            library_functions=[lambda u: u],
            function_names=[lambda u: u],
            derivative_order=WEAK["derivative_order"],
            spatiotemporal_grid=grid,
            include_bias=True,
            include_interaction=False,
            K=K,
            H_xt=np.asarray([WEAK["half_width_fraction"] * np.ptp(a) for a in coords]),
            p=WEAK["polynomial_power"],
            diff_kwargs={"order": 4},
        )
        X = weak_transform_batches(lib, raw)
        outasts = [["Const", 1.0]] + asts.copy()
        outnames = ["1"] + names.copy()
        for mi in lib.multiindices:
            for n, e in zip(names, asts):
                outasts.append(deriv_ast(e, mi, axes))
                outnames.append("D" + "".join(a * int(k) for a, k in zip(axes, mi)) + "(" + n + ")")
        assert X.shape[1] == len(outasts)
        Y = []
        for t in meta["targets"]:
            f = target_field(block, t)
            if t.get("multiplier"):
                m = block["fields"][t["multiplier"]]
                if not np.allclose(m, m[0:1], rtol=1e-12, atol=1e-12):
                    raise ValueError("Weak target multiplier must be stationary in time")
                f = f * m
            if f.shape[0] == 1:
                f = np.repeat(f, 9, axis=0)
            f = np.moveaxis(f, 0, -1)
            order = t["time_order"]
            orders = [0] * len(axes) + [order]
            Y.append(
                [
                    (-1) ** order
                    * np.sum(weights_for(lib, k, coords, orders) * f[np.ix_(*lib.inds_k[k])])
                    for k in range(K)
                ]
            )
        allX.append(X)
        allY.append(np.column_stack(Y))
        records.append(
            {
                "trajectory": block["trajectory"],
                "K": K,
                "p": WEAK["polynomial_power"],
                "H_xt": lib.H_xt.tolist(),
                "time_order": [t["time_order"] for t in meta["targets"]],
            }
        )
    keep = admissible_columns(outasts, meta)
    return (
        np.concatenate(allX)[:, keep],
        np.concatenate(allY),
        [outnames[i] for i in keep],
        [outasts[i] for i in keep],
        records,
    )


def threshold_ridge(X, y, alpha, threshold):
    """Sequential threshold ridge regression (Rudy et al., 2017)."""
    keep = np.arange(X.shape[1])
    coef = np.zeros(X.shape[1])
    for iteration in range(EXPLICIT["max_iterations"] + 1):
        design = X if iteration == 0 else X[:, keep]
        gram = design.T.dot(design) + alpha * np.eye(keep.size)
        coef[keep] = np.linalg.lstsq(gram, design.T.dot(y[:, None]), rcond=None)[0][:, 0]
        next_keep = np.flatnonzero(abs(coef) >= threshold)
        if not next_keep.size and not iteration:
            return coef
        if next_keep.size in (0, keep.size) or iteration == EXPLICIT["max_iterations"]:
            break
        coef[abs(coef) < threshold] = 0
        keep = next_keep
    coef[keep] = np.linalg.lstsq(X[:, keep], y[:, None], rcond=None)[0][:, 0]
    return coef


def fit_explicit(X, Y, V, W, method, seed, started, seconds, n_models, asts, names, meta):
    sx = np.sqrt(np.mean(X * X, axis=0)).clip(1e-14)
    Z = X / sx
    valid = np.isfinite(Z).all(0) & (np.linalg.norm(X, axis=0) > 1e-12)
    Z = Z[:, valid]
    sxv = sx[valid]
    best = [None] * Y.shape[1]
    candidates = []
    for qi in range(Y.shape[1]):
        ys = max(float(np.sqrt(np.mean(Y[:, qi] ** 2))), 1e-14)
        yn = Y[:, qi] / ys
        for alpha, th in itertools.product(EXPLICIT["ridge"], EXPLICIT["threshold"]):
            if time.perf_counter() - started > seconds:
                break
            if method == "PDE-FIND":
                c = threshold_ridge(Z, yn, alpha, th)
            else:
                opt = ps.STLSQ(
                    threshold=th,
                    alpha=alpha,
                    max_iter=EXPLICIT["max_iterations"],
                    normalize_columns=False,
                )
                if method == "Weak-SINDy":
                    opt.fit(Z, yn)
                    c = opt.coef_.ravel()
                else:
                    np.random.seed(seed)
                    ens = ps.EnsembleOptimizer(
                        opt=opt,
                        library_ensemble=True,
                        n_models=n_models,
                        n_candidates_to_drop=max(
                            1, Z.shape[1] - int(ENSEMBLE["library_fraction"] * Z.shape[1])
                        ),
                        ensemble_aggregator=lambda cs: np.mean(cs, axis=0),
                    )
                    ens.fit(Z, yn)
                    C = np.asarray(ens.coef_list)[:, 0, :]
                    keep = np.flatnonzero(np.mean(C != 0, axis=0) >= ENSEMBLE["library_frequency"])
                    c = np.zeros(Z.shape[1])
                    if len(keep):
                        np.random.seed(seed + 10000)
                        ens2 = ps.EnsembleOptimizer(
                            opt=ps.STLSQ(threshold=th, alpha=alpha, max_iter=EXPLICIT["max_iterations"]),
                            bagging=True,
                            n_models=n_models,
                            n_subset=len(Z),
                            replace=True,
                            ensemble_aggregator=lambda cs: np.mean(cs, axis=0),
                        )
                        ens2.fit(Z[:, keep], yn)
                        D = np.asarray(ens2.coef_list)[:, 0, :]
                        cc = np.mean(D, axis=0)
                        cc[np.mean(D != 0, axis=0) < ENSEMBLE["bootstrap_frequency"]] = 0
                        c[keep] = cc
            coef = np.zeros(X.shape[1])
            coef[valid] = c * ys / sxv
            k = np.count_nonzero(coef)
            s, mse = score(W[:, qi], V @ coef, k)
            row = {
                "target": qi,
                "alpha": alpha,
                "threshold": th,
                "n_terms": int(k),
                "validation_relative_mse": mse,
                "selection_score": s,
                "coefficients": coef.tolist(),
            }
            candidates.append(row)
            if np.isfinite(s) and (
                best[qi] is None or (s, k) < (best[qi]["selection_score"], best[qi]["n_terms"])
            ):
                best[qi] = row
    return best, candidates


def fit_pi(X, Y, U, V, W, UV, inputs, asts, names, started, seconds, out, meta):
    best = []
    candidates = []
    for qi in range(Y.shape[1]):
        # Implicit time-factor monomials up to degree two, uniformly for every observed state.
        factors = [np.ones(len(X))]
        vf = [np.ones(len(V))]
        fa = [["Const", 1.0]]
        for _, ex, ix in monomials(inputs, 2)[1:]:
            factors.append(np.prod(U[:, ix], axis=1))
            vf.append(np.prod(UV[:, ix], axis=1))
            fa.append(ex)
        A = np.column_stack([X] + [x * Y[:, qi] for x in factors])
        scale = np.linalg.norm(A, axis=0).clip(1e-14)
        Z = A / scale
        R = qr(Z, mode="economic")[1]
        winner = None
        for th in IMPLICIT["threshold"]:
            if time.perf_counter() - started > seconds:
                break
            for j in range(X.shape[1], A.shape[1]):
                if time.perf_counter() - started > seconds:
                    break
                opt = ps.SINDyPI(
                    threshold=th,
                    thresholder="l1",
                    tol=IMPLICIT["tolerance"],
                    max_iter=IMPLICIT["max_iterations"],
                    normalize_columns=False,
                    model_subset=[j],
                )

                def alarm(*_):
                    raise TimeoutError("SINDy-PI discovery time budget reached")

                signal.signal(signal.SIGALRM, alarm)
                signal.alarm(max(1, int(seconds - (time.perf_counter() - started))))
                try:
                    with (out / "official_solver.log").open(
                        "a", buffering=1
                    ) as log, contextlib.redirect_stdout(log):
                        opt.fit(R, np.zeros((len(R), 1)))
                except TimeoutError:
                    break
                finally:
                    signal.alarm(0)
                row = opt.coef_[j]
                rel = -row.copy()
                rel[j] = 1.0
                rel[np.abs(rel) < 1e-5] = 0.0
                physical = rel / scale
                den = np.column_stack(vf) @ physical[X.shape[1] :]
                if np.min(abs(den)) < 1e-8 * max(np.max(abs(den)), 1e-30):
                    continue
                prediction = -(V @ physical[: X.shape[1]]) / den
                k = int(np.count_nonzero(rel) - 1)
                s, mse = score(W[:, qi], prediction, k)
                cand = {
                    "target": qi,
                    "threshold": th,
                    "left_index": j,
                    "n_terms": k,
                    "validation_relative_mse": mse,
                    "selection_score": s,
                }
                candidates.append(cand)
                if np.isfinite(s) and (winner is None or s < winner["selection_score"]):
                    norm = (
                        physical[X.shape[1]]
                        if abs(physical[X.shape[1]]) > 1e-15
                        else np.max(abs(physical[X.shape[1] :]))
                    )
                    p = physical / norm
                    da = [["Mul", ["Const", float(c)], a] for c, a in zip(p[X.shape[1] :], fa) if c != 0]
                    denast = da[0]
                    for a in da[1:]:
                        denast = ["Add", denast, a]
                    eq = terms(-p[: X.shape[1]], asts, names)
                    if len(da) != 1 or p[X.shape[1]] != 1.0:
                        for q in eq:
                            q["expression"] = ["Div", q["expression"], denast]
                    winner = {**cand, "equation": eq, "implicit_relation": p.tolist()}
                    save(
                        out / "checkpoint.json",
                        {"target": qi, "selected": winner, "completed_candidates": len(candidates)},
                    )
        best.append(winner)
    return best, candidates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--condition", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--method", choices=["PDE-FIND", "Weak-SINDy", "E-WSINDy", "SINDy-PI"], required=True
    )
    args = parser.parse_args()
    info = json.loads((args.data / "metadata.json").read_text(encoding="utf-8"))
    case = next((row for row in info["conditions"] if row["id"] == args.condition), None)
    if case is None or not args.condition.replace("_", "").isalnum():
        parser.error("Unknown condition")
    method = args.method
    flux = "a" in info["fields"]
    if not flux and method == "PDE-FIND":
        parser.error("Choose a prescribed velocity profile for PDE-FIND.")
    global ps
    if method != "PDE-FIND":
        # PySINDy 1.7 uses both aliases in its weak quadrature.
        if not hasattr(np, "product"):
            np.product = np.prod
        if not hasattr(np, "math"):
            np.math = math
        import pysindy as ps
    coef = "a" if flux else "v"
    with np.load(args.data / args.condition / "observations.npz") as arrays:
        u, v = arrays["u"], arrays[coef]
        coords = {"x": arrays["x"], "t": arrays["t"]}
    meta = {
        "fields": [{"name": "u", "role": "state"}, {"name": coef, "role": "observed_coefficient"}],
        "spatial_axes": ["x"],
        "targets": [{"field": "u", "time_order": 1}],
        "boundary": {"x": "periodic"},
    }
    inputs = ["u", coef]

    def split(group):
        return [
            {"fields": {"u": u[i], coef: v[i]}, "coords": coords, "trajectory": i}
            for i in case.get(group, info.get(group))
        ]

    train, validation = split("train_groups"), split("validation_groups")
    out = args.output / method / args.condition
    out.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    clock = "flux_SINDy-PI" if flux and method == "SINDy-PI" else "flux" if flux else "transport"
    seconds = CONFIG["seconds"][clock]
    fit_seed = CONFIG["fit_seed"]
    validation_seed = CONFIG["validation_seed"]
    if method in ("Weak-SINDy", "E-WSINDy"):
        X, Y, names, asts, _ = weak_features(train, meta, inputs, fit_seed)
        V, W, _, _, _ = weak_features(validation, meta, inputs, validation_seed)
    else:
        X, Y, U, names, asts = strong_features(train, meta, inputs, seed=fit_seed)
        V, W, UV, _, _ = strong_features(validation, meta, inputs, seed=validation_seed)
    if method == "SINDy-PI":
        best, candidates = fit_pi(X, Y, U, V, W, UV, inputs, asts, names, started, seconds, out, meta)
        equation = best[0]["equation"] if best[0] else []
    else:
        best, candidates = fit_explicit(
            X, Y, V, W, method, fit_seed, started, seconds, ENSEMBLE["ensemble_size"], asts, names, meta
        )
        equation = terms(best[0]["coefficients"], asts, names) if best[0] else []
    save(
        out / "result.json",
        {
            "method": method,
            "condition": args.condition,
            "terms": equation,
            "selected": best[0],
            "features": names,
            "candidates": candidates,
        },
    )
    print(out / "result.json")


if __name__ == "__main__":
    main()
