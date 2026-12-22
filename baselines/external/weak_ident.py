"""WeakIdent author weak convolution, subspace pursuit, trimming and narrow fit."""
from __future__ import annotations
import os

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "4"
import argparse, contextlib, itertools, json, signal, sys, time, traceback, types
from pathlib import Path
import numpy as np
from inputs import (
    inputs as read_inputs,
    save,
    sha,
    monomials,
    multiindices,
    deriv_ast,
    terms,
    score,
    admissible_columns,
)

AUTHOR = Path(os.environ["DEDUCE_UPSTREAM"])
sys.path.insert(0, str(AUTHOR))
stub = types.ModuleType("utils.output_writing")
stub.write_output_tables = lambda *a, **k: None
sys.modules["utils.output_writing"] = stub
import model as native
from utils.helpers import set_hist_bins
from utils.calculations import two_piece_fit_v2

TAUS = [0.01, 0.03, 0.05, 0.08, 0.12]


def schema(meta, inputs):
    fields = [f["name"] for f in meta["fields"]]
    n = len(fields)
    axes = meta["spatial_axes"]
    d = len(axes)
    rows = []
    asts = []
    names = []
    mons = monomials(inputs, 3)
    for mn, ma, ix in mons:
        beta = [0] * n
        for i in ix:
            beta[fields.index(inputs[i])] += 1
        for mi in [tuple([0] * d)] if not ix else [tuple([0] * d)] + multiindices(d, 4):
            rows.append(beta + list(mi) + [0])
            asts.append(deriv_ast(ma, mi, axes))
            names.append(
                mn if not any(mi) else "D" + "".join(a * k for a, k in zip(axes, mi)) + "(" + mn + ")"
            )
    keep = admissible_columns(asts, meta)
    rows = [rows[i] for i in keep]
    asts = [asts[i] for i in keep]
    names = [names[i] for i in keep]
    rhs = {tuple(r): (n, a) for r, n, a in zip(rows, names, asts)}
    lhs = []

    def target_powers(ex):
        if len(ex) == 1:
            p = np.zeros(n, dtype=int)
            p[fields.index(ex[0])] = 1
            return p
        if ex[0] == "Mul":
            return target_powers(ex[1]) + target_powers(ex[2])
        if ex[0] == "Pow" and isinstance(ex[2], int) and ex[2] >= 0:
            return target_powers(ex[1]) * ex[2]
        raise ValueError("Author WeakIdent target must be an observed monomial")

    for t in meta["targets"]:
        beta = target_powers(t.get("expression", [t["field"]])).tolist()
        if t.get("multiplier"):
            beta[fields.index(t["multiplier"])] += 1
        row = beta + [0] * d + [t["time_order"]]
        rows.append(row)
        lhs.append(tuple(row))
    # Author convolution groups adjacent equal monomials and expects constant row first.
    zero = tuple([0] * (n + d + 1))
    if zero not in map(tuple, rows):
        rows.append(list(zero))
    dictionary = np.array(sorted(set(map(tuple, rows))), dtype=float)
    lhsidx = np.array([np.flatnonzero(np.all(dictionary == r, axis=1))[0] for r in lhs], int)
    rhsidx = np.array([i for i, r in enumerate(dictionary) if tuple(r) in rhs], int)
    return (
        fields,
        dictionary,
        lhsidx,
        rhsidx,
        [rhs[tuple(dictionary[i])][0] for i in rhsidx],
        [rhs[tuple(dictionary[i])][1] for i in rhsidx],
    )


def matrix(blocks, meta, fields, dictionary):
    Ws = []
    Ss = []
    axes = meta["spatial_axes"]
    original = native.compute_test_function_para
    if len(axes) > 2:
        raise ValueError("Author WeakIdent convolution currently covers one or two spatial axes")
    original_test_funs = native.compute_test_funs
    max_dt = max(1, max(t.get("time_order", 1) for t in meta["targets"]))

    def test_funs(mx, mt, px, pt, max_dx):
        return native.compute_discrete_phi(mx, max_dx, px), native.compute_discrete_phi(mt, max_dt, pt)

    native.compute_test_funs = test_funs
    for b in blocks:
        coord = [b["coords"][a] for a in axes] + [b["coords"]["t"]]
        raw = [np.moveaxis(b["fields"][f], 0, -1) for f in fields]
        if len(coord[-1]) == 1:
            coord[-1] = np.linspace(0.0, 1.0, 17)
            raw = [np.repeat(f, 17, axis=-1) for f in raw]
        u = np.stack(raw)
        xs = np.empty(len(coord), dtype=object)
        for i, c in enumerate(coord):
            xs[i] = c.reshape(-1, 1)
        spacings = [float(c[1] - c[0]) for c in coord[:-1]]
        if not np.allclose(spacings, spacings[0]):
            raise ValueError("Author WeakIdent assumes equal spatial spacing on its tensor grid")

        def para(data, coordinates, max_dx):
            if all(t["time_order"] == 0 for t in meta["targets"]):
                return max(2, int(0.15 * min(f.shape[0] for f in coordinates[:-1]))), 3, 8, 8
            idx = [fields.index(f["name"]) for f in meta["fields"] if f.get("role") == "state"]
            return original(data[idx], coordinates, max_dx)

        native.compute_test_function_para = para
        W, S = native.build_feature_matrix_and_scale_matrix(u, xs, 4, 5, 6, dictionary, False)
        Ws.append(W)
        Ss.append(S)
    native.compute_test_function_para = original
    native.compute_test_funs = original_test_funs
    return np.concatenate(Ws), np.concatenate(Ss)


def dynamic_rows(dictionary, S, n, dim):
    if n <= 2:
        tags = native.find_idx_of_interesting_feature(n, dim, False, 4)
    else:
        tags = []
        # Lift the author's one/two-field patterns over every field and ordered pair.
        for width in (1, 2):
            local = native.find_idx_of_interesting_feature(width, dim, False, 4)
            for ids in itertools.permutations(range(n), width):
                for tag in local:
                    row = np.zeros(n + dim + 1, int)
                    row[n:] = tag[width:]
                    for i, j in enumerate(ids):
                        row[j] = tag[i]
                    tags.append(row)
        tags = np.unique(tags, axis=0)
    lookup = {tuple(row.astype(int)) for row in tags}
    mask = np.array([tuple(row.astype(int)) in lookup for row in dictionary])
    if not mask.any():
        raise ValueError("No native dynamic-region features in the observable dictionary")
    s = np.sum(abs(S[:, mask]), axis=1)
    ind = np.argsort(s)
    if np.ptp(s) < 1e-20:
        return ind
    hist, _ = np.histogram(s, bins=set_hist_bins(False))
    hist = np.cumsum(hist)
    y = np.r_[1, hist]
    transition = int(two_piece_fit_v2(hist))
    return ind[max(0, int(y[transition] - 1)) : int(y[-1])]


def run_case(a, out):
    start = time.perf_counter()
    report = {
        "method": "WeakIdent",
        "case": a.case,
        "seed": a.seed,
        "equations": None,
        "adapter_sha256": sha(__file__),
        "status": "initializing",
    }
    best = []
    candidates = []

    def alarm(*_):
        raise TimeoutError("Wall-time budget reached")

    signal.signal(signal.SIGALRM, alarm)
    signal.alarm(a.seconds)
    try:
        meta, inputs, blocks, digests = read_inputs(a)
        fields, D, lhs, rhs, names, asts = schema(meta, inputs)
        report.update(
            targets=meta["targets"], data_sha256=digests, library_names=names, library_asts=asts
        )
        report["configuration"] = {
            "native_interesting_feature_tags": True,
            "max_sparsity": native.set_sparsity_level(
                False, len(meta["targets"]), len(meta["spatial_axes"])
            ),
            "max_poly": 3,
            "max_dx": 4,
            "taus": TAUS,
            "test_read": False,
        }
        W, S = matrix(blocks["train"], meta, fields, D)
        V, VS = matrix(blocks["validation"], meta, fields, D)
        rows = dynamic_rows(D, S, len(fields), len(meta["spatial_axes"]))
        best = [None] * len(meta["targets"])
        candidates = []
        # Per-target calls retain the author's limit for the full target system.
        native_sparsity = native.set_sparsity_level
        native.set_sparsity_level = lambda is_ode, n, dim: native_sparsity(
            is_ode, len(meta["targets"]), dim
        )
        for qi, target in enumerate(meta["targets"]):
            valid = (
                np.isfinite(W[:, rhs]).all(0)
                & (np.linalg.norm(W[:, rhs], axis=0) > 1e-12)
                & (np.mean(abs(S[rows][:, rhs]), axis=0) > 1e-14)
            )
            rr = rhs[valid]
            col = np.r_[lhs[qi], rr]
            A = W[:, col]
            AS = S[:, col]
            winner = None
            for tau in TAUS:
                np.random.seed(a.seed)
                _, _, c = native.diff_eqn_identification(
                    tau,
                    1,
                    len(meta["spatial_axes"]),
                    False,
                    np.array([0]),
                    np.arange(1, len(col)),
                    A,
                    AS,
                    rows,
                )
                coef = np.zeros(len(rhs))
                coef[valid] = c[:, 0]
                pred = V[:, rhs] @ coef
                k = np.count_nonzero(coef)
                sc, mse = score(V[:, lhs[qi]], pred, k)

                row = {
                    "target": qi,
                    "tau": tau,
                    "n_terms": int(k),
                    "validation_relative_mse": mse,
                    "selection_score": sc,
                    "coefficients": coef.tolist(),
                }
                candidates.append(row)
                if winner is None or sc < winner["selection_score"]:
                    winner = row
                    best[qi] = winner
                save(
                    out / "checkpoint.json",
                    {"target": qi, "selected": best, "completed_candidates": len(candidates)},
                )
        report.update(
            status="completed" if all(best) else "no_valid_static_pde",
            equations=[terms(b["coefficients"], asts, names) if b else None for b in best],
            selected=best,
            targets=meta["targets"],
            data_sha256=digests,
            library_names=names,
            library_asts=asts,
            source_sha256={str(p.relative_to(AUTHOR)): sha(p) for p in AUTHOR.rglob("*.py")},
            configuration={
                "max_poly": 3,
                "max_dx": 4,
                "cross_derivatives": True,
                "skip_x": 5,
                "skip_t": 6,
                "taus": TAUS,
                "test_read": False,
                "selection": "author training subspace pursuit and trim followed by validation selection",
                "native_interesting_feature_tags": True,
                "dynamic_region_extension": "native one/two-field patterns lifted over all fields and ordered pairs when more than two observed fields",
                "max_sparsity": native_sparsity(False, len(meta["targets"]), len(meta["spatial_axes"])),
            },
            feature_shapes={"train": list(W.shape), "validation": list(V.shape)},
            adaptations=[
                "generic tag enumeration for mixed derivatives",
                "NumPy integer-index compatibility",
                "per-target native identification with all observed fields in dictionary",
                "static source and second time-derivative target tags",
                "known stationary multiplier stays inside temporal weak derivative",
            ],
        )
        save(out / "candidates.json", candidates)
    except TimeoutError:
        report.update(
            status="budget_exhausted_with_candidate"
            if best and all(best)
            else "budget_exhausted_partial",
            selected=best,
        )
        if best:
            report["equations"] = [terms(b["coefficients"], asts, names) if b else None for b in best]
        save(out / "candidates.json", candidates)
    except Exception:
        report.update(status="adapter_or_environment_error", error=traceback.format_exc())
        print(report["error"], flush=True)
    finally:
        signal.alarm(0)
    report["total_seconds"] = time.perf_counter() - start
    save(out / "result.json", report)
