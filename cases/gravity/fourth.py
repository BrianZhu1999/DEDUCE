"""Fit and compare every nonempty subset of the frozen six tensor columns."""
import csv, hashlib, json, math, resource, time
import numpy as np
from scipy import linalg
import itertools, mpmath as mp

GRIDS = (32, 64, 128)
MP_DIGITS = 80
mp.mp.dps = MP_DIGITS


def gram(x):
    """Sum binary64 outer products exactly with integer mantissas, then convert to multiprecision."""
    a = x.reshape(-1, 6)
    integers = []
    exps = []
    for j in range(6):
        parts = [float(v).as_integer_ratio() for v in a[:, j]]
        e = max(q.bit_length() - 1 for p, q in parts)
        integers.append([p << (e - q.bit_length() + 1) for p, q in parts])
        exps.append(e)
    h = mp.zeros(6)
    for i, j in itertools.combinations_with_replacement(range(6), 2):
        raw = sum(a * b for a, b in zip(integers[i], integers[j]))
        h[i, j] = h[j, i] = mp.ldexp(mp.mpf(raw), -exps[i] - exps[j]) / len(x)
    return h


def digits(x):
    return mp.nstr(x, 50)


def outvec(x):
    return [float(v) for v in x]


def safe_div(a, b):
    return float(a / b) if b > 0 else None


def dot(g, b, c):
    return (b.T * g * c)[0]


def fit_matrix(g, h, mask, scales):
    active = [j for j in range(6) if mask & (1 << j)]
    sub = mp.matrix([[g[i, j] for j in active] for i in active])
    eig, vec = mp.eigsy(sub)
    assert min(eig) >= -mp.mpf("1e-73") * max(max(eig), 1)
    eig = [max(mp.mpf(0), v) for v in eig]
    # Ties in the most important component follow the original column order.
    # The tolerance is only the roundoff level of the multiprecision eigensolver.
    maximum = max(abs(vec[i, 0]) for i in range(len(active)))
    pivot = next(i for i in range(len(active)) if maximum - abs(vec[i, 0]) < mp.eps * 1024)
    sign = mp.sign(vec[pivot, 0])
    b = mp.zeros(6, 1)
    for i, j in enumerate(active):
        b[j] = vec[i, 0] * sign
    phys = mp.matrix([b[j] / scales[j] for j in range(6)])
    singular = [mp.sqrt(v) for v in reversed(eig)]
    gap = (eig[1] - eig[0]) if len(eig) > 1 else None
    # If structurally repeated at working precision, save a complete minimizer basis.
    tol = mp.eps * 1024 * max(max(eig), 1)
    minimizers = []
    for k, w in enumerate(eig):
        if w - eig[0] > tol:
            break
        v = mp.zeros(6, 1)
        for i, j in enumerate(active):
            v[j] = vec[i, k]
        minimizers.append(outvec(v))
    pp = [j for j in active if j != 1]
    affine = None
    if 1 in active and pp:
        other = mp.eigsy(mp.matrix([[g[i, j] for j in pp] for i in pp]), eigvals_only=True)
        affine = safe_div(mp.sqrt(other[len(pp) - 1]), mp.sqrt(max(other[0], 0)))
    dev = mp.sqrt(max(dot(g, b, b), 0))
    hold = mp.sqrt(max(dot(h, b, b), 0))
    row = dict(
        mask=mask,
        active=active,
        terms=len(active),
        b=outvec(b),
        b_decimal=[digits(v) for v in b],
        physical=outvec(phys),
        D1=outvec(phys / phys[1]) if phys[1] else None,
        dev_rms=float(dev),
        hold_rms=float(hold),
        singular_values=outvec(singular),
        sv_min=float(singular[-1]),
        matrix_condition=safe_div(singular[0], singular[-1]),
        gap_squared=None if gap is None else float(gap),
        gap_singular=None if gap is None else float(singular[-2] - singular[-1]),
        minimizer_dimension=len(minimizers),
        minimizer_basis=minimizers,
        tangent_condition=None if gap is None else safe_div(eig[-1] - eig[0], gap),
        tangent_design_condition=None if gap is None else safe_div(singular[0], singular[-2]),
        affine_D1_normalized_condition=affine,
    )
    return b, row, dev, hold


def differences(b, c, g, h, dp, dc, hp, hc):
    sg = 1 if mp.fdot(b, c) >= 0 else -1
    c = c * sg
    d = c - b
    total = c + b
    # Polarization on the unit sphere. These products resolve small signed changes
    # even when both displayed RMS values round to the same number.
    dev = dot(g, d, total)
    hold = dot(h, d, total)
    return dict(
        dev_delta_mse=float(dev),
        hold_delta_mse=float(hold),
        dev_delta_rms=float(dev / (dc + dp)) if dc + dp else 0.0,
        hold_delta_rms=float(hold / (hc + hp)) if hc + hp else 0.0,
        dev_delta_mse_decimal=digits(dev),
        hold_delta_mse_decimal=digits(hold),
        alignment=int(sg),
        projective_chord=float(mp.norm(d)),
    )


COLUMNS = ("g", "D", "H1", "H2", "T", "g_tau")
ORDERS = (0, 2, 4, 4, 0, 0)
EPS = np.finfo(float).eps


def digest(path):
    with path.open("rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def save(path, obj):
    with path.open("x", encoding="utf8") as f:
        json.dump(obj, f, indent=2, allow_nan=False)


def table(path, rows):
    with path.open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def get_designs(directory):
    bundle = {}
    meta = None
    for n in GRIDS:
        with np.load(directory / f"n{n}.npz", allow_pickle=False) as file:
            fields = {k: file[k] for k in ("train", "time16", "time", "idx16", "xyz")}
            if meta is None:
                meta = fields
            for k in fields:
                np.testing.assert_array_equal(meta[k], fields[k])
            x = file["X"]
        assert x.shape == (384, 16, 6) and np.isfinite(x).all()
        bundle[n] = x.astype(np.float64)
    train = meta["train"].astype(bool)
    ticks = meta["time16"]
    for t in (2, 3):
        assert (sum(train & (ticks == t)), sum(~train & (ticks == t))) == (128, 64)
    return bundle, train, ticks


def fixed_scales(bundle, train):
    rms = lambda x: np.sqrt(np.mean(np.sum(x * x, axis=1), axis=0))
    coarse = rms(bundle[32][train])
    assert coarse[0] > 0 and coarse[1] > 0 and coarse[4] > 0
    floor = coarse.copy()
    floor[2:4] = max(coarse[2], coarse[3], coarse[1] ** 2 / coarse[0])
    floor[5] = max(coarse[4], coarse[5])
    delta = np.stack([rms((bundle[n] - bundle[n // 2])[train]) for n in GRIDS[1:]])
    return np.maximum(floor, delta.max(axis=0)), coarse, delta


def solve(bundle, train, ticks, scales, out):
    fits = {}
    deltas = []
    ranks = []
    designs = {}
    clock = time.perf_counter()
    for n in GRIDS:
        for tag, keep in [
            ("joint", np.ones(len(ticks), bool)),
            ("2", ticks == 2),
            ("3", ticks == 3),
        ]:
            dev = keep & train
            hold = keep & ~train
            raw = bundle[n]
            X = raw / scales
            A = X[dev].reshape(-1, 6) / np.sqrt(sum(dev))
            designs[n, tag] = A
            gd = gram(raw[dev])
            gh = gram(raw[hold])
            for i in range(6):
                for j in range(6):
                    norm = mp.mpf(scales[i]) * mp.mpf(scales[j])
                    gd[i, j] /= norm
                    gh[i, j] /= norm
            previous = designs.get((n // 2, tag))
            uncertainty = linalg.norm(A - previous, 2) if previous is not None else None
            singular = linalg.svdvals(A)
            norms = np.linalg.norm(A, axis=0)
            correlation = (A.T @ A) / np.outer(np.where(norms, norms, 1), np.where(norms, norms, 1))
            ranks.append(
                dict(
                    n=n,
                    time=tag,
                    spectrum=singular.tolist(),
                    column_rms=norms.tolist(),
                    cosines=correlation.tolist(),
                    machine_rank=int(np.linalg.matrix_rank(A)),
                    increment_norm=uncertainty,
                    rank_above_increment=(
                        int(sum(singular > max(uncertainty, 64 * EPS * singular[0])))
                        if previous is not None
                        else None
                    ),
                )
            )
            cache = {}
            point = []
            for m in range(1, 64):
                b, r, rd, rh = fit_matrix(gd, gh, m, scales)
                ids = r["active"]
                x = X[keep].astype(np.longdouble)
                bc = np.array(r["b_decimal"], np.longdouble)
                res = np.asarray(x @ bc, dtype=float)
                empirical = linalg.norm(res[train[keep]]) / np.sqrt(sum(dev))
                assert abs(empirical - float(rd)) <= 2e-14 * max(1, empirical)
                # Rectangular SVD independently checks the spectrum from exact binary sums.
                s = linalg.svdvals(A[:, ids])
                assert np.allclose(s, r["singular_values"], atol=1e-13, rtol=1e-13)
                r.update(
                    n=n,
                    time=tag,
                    formal_order=max(ORDERS[j] for j in ids),
                    fitted_order=max(ORDERS[j] for j in ids if b[j] != 0),
                    complexity=len(ids) - 1,
                )
                fits[n, tag, m] = r
                cache[m] = (b, rd, rh)
                point.append(res)
            for m, (b, rd, rh) in cache.items():
                for j in fits[n, tag, m]["active"]:
                    c = m ^ (1 << j)
                    if c:
                        bc, cd, ch = cache[c]
                        deltas.append(
                            dict(
                                n=n,
                                time=tag,
                                parent=m,
                                child=c,
                                drop=j,
                                **differences(b, bc, gd, gh, rd, cd, rh, ch),
                            )
                        )
            np.savez_compressed(
                out / f"pointwise_{n}_{tag}.npz",
                residual=np.stack(point),
                train=train[keep],
                indices=np.flatnonzero(keep),
            )
    save(out / "fits.json", list(fits.values()))
    save(out / "spectra.json", ranks)
    table(out / "residual_changes.csv", deltas)
    assert len(fits) == 567 and len(deltas) == 1674
    return fits, designs, time.perf_counter() - clock


def classify(fits, designs):
    edge_rows = []
    class_rows = []
    decisions = {}
    stability = []
    for tag in ("joint", "2", "3"):
        verdicts = {}
        ndata = 256 if tag == "joint" else 128
        for mask in range(1, 64):
            parents = [fits[n, tag, mask] for n in GRIDS]
            coeff = np.array([p["b"] for p in parents])
            for k in (1, 0):
                if coeff[k] @ coeff[k + 1] < 0:
                    coeff[k] *= -1
            for k, n in enumerate(GRIDS[1:], 1):
                vec = coeff[k] - coeff[k - 1]
                stability.append(
                    dict(
                        n=n,
                        time=tag,
                        mask=mask,
                        projective_chord=float(linalg.norm(vec)),
                        delta_b=vec.tolist(),
                        b=coeff[k].tolist(),
                    )
                )
            for j in parents[0]["active"]:
                child = mask ^ (1 << j)
                if not child:
                    continue
                rec = []
                for k, n in enumerate(GRIDS[1:], 1):
                    A = designs[n, tag]
                    B = designs[n // 2, tag]
                    cf = fits[n, tag, child]
                    basis = linalg.svd(
                        A[:, cf["active"]], full_matrices=False, lapack_driver="gesvd"
                    )[0][:, :-1]
                    col = A[:, j] - basis @ (basis.T @ A[:, j])
                    col -= basis @ (basis.T @ col)
                    length = linalg.norm(col)
                    floor = 64 * EPS * linalg.norm(A, 2)
                    v = col / length if length > floor else np.zeros(len(col))
                    dx = A - B
                    matrix = float(v @ (dx @ coeff[k]))
                    delta_b = coeff[k, j] - coeff[k - 1, j]
                    coef = length * abs(delta_b)
                    noise = max(abs(matrix), coef, floor)
                    child_proj = float(v @ (A @ cf["b"]))
                    parent_proj = float(v @ (A @ coeff[k]))
                    measured_col = linalg.norm(A[:, j]) > max(floor, linalg.norm(dx[:, j]))
                    row = dict(
                        time=tag,
                        n=n,
                        parent=mask,
                        child=child,
                        drop=j,
                        independent_length=length,
                        signal=abs(child_proj),
                        noise=noise,
                        ratio=abs(child_proj) / noise,
                        signed_child_projection=child_proj,
                        signed_parent_projection=parent_proj,
                        signed_matrix_increment=matrix,
                        coefficient_increment=delta_b,
                        coefficient_noise=coef,
                        roundoff_floor=floor,
                        column_resolved=bool(measured_col),
                        direction_unique=bool(
                            length > floor
                            and cf["minimizer_dimension"] == 1
                            and parents[k]["minimizer_dimension"] == 1
                        ),
                        b=coeff[k, j],
                        matrix_order=None,
                        coefficient_order=None,
                        matrix_extrapolated_noise=None,
                        coefficient_extrapolated_noise=None,
                    )
                    if k == 2:
                        pre_matrix = float(v @ ((B - designs[32, tag]) @ coeff[k]))
                        for key, current, previous, unit in [
                            ("matrix", matrix, pre_matrix, 1.0),
                            ("coefficient", delta_b, coeff[1, j] - coeff[0, j], length),
                        ]:
                            if current and previous:
                                p = math.log2(abs(previous / current))
                                row[key + "_order"] = p
                                if p > 0 and previous * current > 0:
                                    row[key + "_extrapolated_noise"] = (
                                        unit * abs(current) / np.expm1(p * np.log(2))
                                    )
                    rec.append(row)
                    edge_rows.append(row)
                coherent = all(r["direction_unique"] and r["column_resolved"] for r in rec)
                above = all(r["ratio"] > 1 for r in rec) and coeff[1, j] * coeff[2, j] > 0
                below = all(r["ratio"] <= 1 for r in rec)
                round_zero = all(
                    abs(b) <= rec[-1]["roundoff_floor"] / max(rec[-1]["independent_length"], EPS)
                    for b in coeff[:, j]
                )
                verdict = (
                    "retain"
                    if coherent and above
                    else ("delete_roundoff" if coherent and below and round_zero else "unresolved")
                )
                verdicts[mask, j] = verdict
                class_rows.append(
                    dict(
                        time=tag,
                        parent=mask,
                        child=child,
                        drop=j,
                        status=verdict,
                        R64=rec[0]["ratio"],
                        R128=rec[1]["ratio"],
                        b32=coeff[0, j],
                        b64=coeff[1, j],
                        b128=coeff[2, j],
                        two_free_intercepts_available=False,
                        roundoff_zero=bool(round_zero),
                    )
                )
        mandatory = sum(1 << j for j in range(6) if verdicts[63, j] == "retain")
        reachable = {63}
        survivors = []
        for mask in sorted(range(1, 64), key=int.bit_count, reverse=True):
            if mask not in reachable:
                continue
            definite = False
            for j in range(6):
                key = (mask, j)
                child = mask & ~(1 << j)
                if key not in verdicts or (child & mandatory) != mandatory:
                    continue
                if verdicts[key] != "retain":
                    reachable.add(child)
                    definite |= verdicts[key] == "delete_roundoff"
            if not definite:
                survivors.append(mask)
        losses = [(m, fits[128, tag, m]["dev_rms"] ** 2) for m in range(1, 64)]

        def best(penalty):
            scores = [(m, loss + penalty * (m.bit_count() - 1)) for m, loss in losses]
            low = min(x[1] for x in scores)
            return [m for m, q in scores if q == low]

        decisions[tag] = dict(
            minimum=best(0),
            fixed=best(1 / ndata),
            adaptive=sorted(survivors),
            mandatory=mandatory,
            reachable=sorted(reachable),
        )
    return edge_rows, class_rows, stability, decisions


def run(inputs, out):
    clock = time.perf_counter()
    out.mkdir(parents=True, exist_ok=False)
    bundle, train, ticks = get_designs(inputs)
    scales, coarse, delta = fixed_scales(bundle, train)
    save(
        out / "scales.json",
        dict(
            columns=COLUMNS,
            scales=scales.tolist(),
            coarse=coarse.tolist(),
            adjacent=delta.tolist(),
            sources={str(n): digest(inputs / f"n{n}.npz") for n in GRIDS},
        ),
    )
    fits, A, ft = solve(bundle, train, ticks, scales, out)
    start = time.perf_counter()
    er, cl, st, dc = classify(fits, A)
    table(out / "edges.csv", er)
    table(out / "classifications.csv", cl)
    save(out / "stability.json", st)
    save(out / "decisions.json", dc)
    save(
        out / "resources.json",
        dict(
            fit_s=ft,
            selection_s=time.perf_counter() - start,
            wall_s=time.perf_counter() - clock,
            peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        ),
    )

    return dc["joint"]["adaptive"]
