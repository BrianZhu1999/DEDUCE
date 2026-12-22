"""Homogeneous total least squares on all 15 supports. The solver reads only frozen design data."""
import csv, math, json, hashlib, itertools, resource, time
import mpmath as mp
import numpy as np
from scipy import linalg

GRIDS = (16, 32, 64, 128)
MP_DIGITS = 80
mp.mp.dps = MP_DIGITS


def sha(p):
    with p.open("rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def gram(x):
    """Sum binary64 outer products exactly with integer mantissas, then convert to multiprecision."""
    a = x.reshape(-1, 4)
    integers = []
    exps = []
    for j in range(4):
        parts = [float(v).as_integer_ratio() for v in a[:, j]]
        e = max(q.bit_length() - 1 for p, q in parts)
        integers.append([p << (e - q.bit_length() + 1) for p, q in parts])
        exps.append(e)
    h = mp.zeros(4)
    for i, j in itertools.combinations_with_replacement(range(4), 2):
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
    active = [j for j in range(4) if mask & (1 << j)]
    sub = mp.matrix([[g[i, j] for j in active] for i in active])
    eig, vec = mp.eigsy(sub)
    assert min(eig) >= -mp.mpf("1e-73") * max(max(eig), 1)
    eig = [max(mp.mpf(0), v) for v in eig]
    # Ties in the most important component follow the original column order.
    # The tolerance is only the roundoff level of the multiprecision eigensolver.
    maximum = max(abs(vec[i, 0]) for i in range(len(active)))
    pivot = next(i for i in range(len(active)) if maximum - abs(vec[i, 0]) < mp.eps * 1024)
    sign = mp.sign(vec[pivot, 0])
    b = mp.zeros(4, 1)
    for i, j in enumerate(active):
        b[j] = vec[i, 0] * sign
    phys = mp.matrix([b[j] / scales[j] for j in range(4)])
    singular = [mp.sqrt(v) for v in reversed(eig)]
    gap = (eig[1] - eig[0]) if len(eig) > 1 else None
    # If structurally repeated at working precision, save a complete minimizer basis.
    tol = mp.eps * 1024 * max(max(eig), 1)
    minimizers = []
    for k, w in enumerate(eig):
        if w - eig[0] > tol:
            break
        v = mp.zeros(4, 1)
        for i, j in enumerate(active):
            v[j] = vec[i, k]
        minimizers.append(outvec(v))
    pp = [j for j in active if j != 0]
    affine = None
    if 0 in active and pp:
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
        G1=outvec(phys / phys[0]) if phys[0] else None,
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
        affine_G1_normalized_condition=affine,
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


def fit(inputs, dest):
    start = time.perf_counter()
    cpu = time.process_time()
    dest.mkdir(exist_ok=False, parents=True)
    bundle = {}
    clks = {}
    hashes = {}
    for n in GRIDS:
        p = inputs / f"n{n}.npz"
        hashes[str(n)] = sha(p)
        with np.load(p, allow_pickle=False) as f:
            x = f["X"]
            train = f["train"].astype(bool)
            time16 = f["time16"]
        assert x.shape == (384, 16, 4) and np.isfinite(x).all() and x.dtype == np.float64
        assert set(time16) == {2, 3} and all(
            sum(train & (time16 == v)) == 128 and sum(~train & (time16 == v)) == 64 for v in [2, 3]
        )
        if bundle:
            assert np.array_equal(train, bundle[16][1]) and np.array_equal(time16, bundle[16][2])
        bundle[n] = (x, train, time16)
    x, train, time16 = bundle[16]
    lengths = gram(x[train])
    scales = [mp.sqrt(lengths[j, j]) for j in range(4)]
    assert min(scales) > 0
    fits = []
    edges = []
    stability = []
    spectral_checks = []
    saved = {}
    scales_ld = np.array([digits(v) for v in scales], dtype=np.longdouble)
    clks["input_and_scales_seconds"] = time.perf_counter() - start
    for n, (x, train, time16) in bundle.items():
        prev = time.perf_counter()
        arr = np.asarray(x, dtype=np.longdouble) / scales_ld
        for tag, take in [("joint", np.ones(len(x), bool)), ("2", time16 == 2), ("3", time16 == 3)]:
            gd = gram(x[train & take])
            gh = gram(x[~train & take])
            for i, j in itertools.product(range(4), repeat=2):
                gd[i, j] /= scales[i] * scales[j]
                gh[i, j] /= scales[i] * scales[j]
            subset = arr[take]
            dv = train[take]
            cache = {}
            pointwise = []
            coefs = []
            for mask in range(1, 16):
                b, r, dev, hold = fit_matrix(gd, gh, mask, scales)
                r.update(n=n, time=tag, dev_points=int(dv.sum()), hold_points=int((~dv).sum()))
                b_ld = np.asarray(r["b_decimal"], dtype=np.longdouble)
                res = (subset * b_ld).sum(axis=-1, dtype=np.longdouble)
                norm2 = (res * res).sum(axis=-1, dtype=np.longdouble)
                assert np.isclose(np.sqrt(norm2[dv].mean()), float(dev), atol=5e-18, rtol=1e-12)
                assert np.isclose(np.sqrt(norm2[~dv].mean()), float(hold), atol=5e-18, rtol=1e-12)
                pointwise.append(np.asarray(res, dtype=float))
                coefs.append(outvec(b))
                # Independent dense binary64 SVD of the rectangular design.
                a = np.ascontiguousarray(
                    subset[dv][:, :, r["active"]].reshape(-1, mask.bit_count()), dtype=float
                ) / np.sqrt(dv.sum())
                _, sv, vt = linalg.svd(a, full_matrices=False, lapack_driver="gesvd")
                oracle = np.asarray(r["b"])[r["active"]]
                aligned = vt[-1] * np.sign(vt[-1] @ oracle)
                delta = float(np.linalg.norm(aligned - oracle))
                svdiff = float(np.max(abs(sv - r["singular_values"])))
                assert svdiff < 5e-13 and (delta < 1e-8 or r["minimizer_dimension"] > 1), (
                    n,
                    tag,
                    mask,
                    delta,
                    svdiff,
                )
                spectral_checks.append(
                    dict(n=n, time=tag, mask=mask, max_delta_sv=svdiff, b_chord=delta)
                )
                cache[mask] = (b, r, dev, hold)
                fits.append(r)
                if n > 16:
                    old = saved[(n // 2, tag, mask)]
                    old_b = old[0]
                    align = 1 if mp.fdot(old_b, b) >= 0 else -1
                    d = b * align - old_b
                    stability.append(
                        dict(
                            n_coarse=n // 2,
                            n_fine=n,
                            time=tag,
                            mask=mask,
                            sign=int(align),
                            aligned_delta_b=outvec(d),
                            aligned_delta_physical=outvec(
                                mp.matrix([d[j] / scales[j] for j in range(4)])
                            ),
                            unit_chord=float(mp.norm(d)),
                            principal_angle_rad=float(2 * mp.asin(min(mp.mpf(1), mp.norm(d) / 2))),
                            delta_G1=None
                            if r["G1"] is None or old[1]["G1"] is None
                            else (np.array(r["G1"]) - old[1]["G1"]).tolist(),
                        )
                    )
                saved[(n, tag, mask)] = (b, r)
            for parent, (b, _, dp, hp) in cache.items():
                for j in range(4):
                    child = parent & ~(1 << j)
                    if not child or child == parent:
                        continue
                    c, _, dc, hc = cache[child]
                    e = differences(b, c, gd, gh, dp, dc, hp, hc)
                    assert e["dev_delta_mse"] >= -1e-70
                    edges.append(dict(n=n, time=tag, parent=parent, child=child, drop=j, **e))
            np.savez_compressed(
                dest / f"pointwise_n{n}_{tag}.npz",
                mask=np.arange(1, 16),
                b=np.array(coefs),
                rows=np.flatnonzero(take),
                train=dv,
                time16=time16[take],
                residual16=np.stack(pointwise),
            )
        clks[f"n{n}_seconds"] = time.perf_counter() - prev
    assert len(fits) == 180 and len(edges) == 336 and len(stability) == 135

    def save(name, v):
        with (dest / name).open("x") as f:
            json.dump(v, f, indent=2, allow_nan=False)

    save(
        "index.json",
        dict(
            scales=outvec(scales),
            scales_decimal=[digits(x) for x in scales],
            column_order=["G", "g", "-T", "g_trace_T"],
            sign="largest normalized coefficient positive; ties use lowest index",
            mp_decimal_places=mp.mp.dps,
            fits=fits,
            edges=edges,
            stability=stability,
            input_sha256=hashes,
        ),
    )
    save("direct_svd_checks.json", spectral_checks)
    save(
        "resources.json",
        dict(
            wall_seconds=time.perf_counter() - start,
            cpu_seconds=time.process_time() - cpu,
            peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            stages=clks,
        ),
    )


EPS = np.finfo(float).eps


def read(p):
    return json.loads(p.read_bytes())


def save(p, values):
    with p.open("x", encoding="utf8") as f:
        json.dump(values, f, ensure_ascii=False, indent=2, allow_nan=False)


def csvout(p, rows):
    with p.open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def rate(a, b):
    return math.log2(abs(a / b)) if a and b else None


def rich(a, b, c):
    d1, d2 = a - b, b - c
    p = rate(d1, d2)
    if p is None or p <= 0 or d1 * d2 <= 0:
        return p, None
    return p, c + (c - b) / np.expm1(p * np.log(2))


def selection(root_of_fit, inputs, out):
    start = time.perf_counter()
    out.mkdir(exist_ok=False, parents=True)
    fits = read(root_of_fit / "index.json")
    rows = {(r["time"], r["mask"], r["n"]): r for r in fits["fits"]}
    scales = np.asarray(fits["scales"])
    X = {}
    for n in GRIDS:
        with np.load(inputs / f"n{n}.npz") as z:
            X[n] = z["X"] / scales
            if n == 16:
                train = z["train"]
                ticks = z["time16"]
                points = z["idx16"]
            else:
                assert (
                    np.array_equal(train, z["train"])
                    and np.array_equal(ticks, z["time16"])
                    and np.array_equal(points, z["idx16"])
                )
    edges = []
    classes = []
    matdiff = []
    baseline = []
    paths = []
    for tag in ("joint", "2", "3"):
        obs = train if tag == "joint" else train & (ticks == int(tag))
        design = {n: X[n][obs].reshape(-1, 4) / np.sqrt(obs.sum()) for n in GRIDS}
        for n in GRIDS[1:]:
            diff = design[n] - design[n // 2]
            for j in range(4):
                matdiff.append(
                    dict(
                        time=tag,
                        n=n,
                        column=j,
                        matrix_column_change=linalg.norm(diff[:, j]),
                        relative_column_change=linalg.norm(diff[:, j])
                        / linalg.norm(design[n][:, j]),
                    )
                )
        decisions = {}
        for parent in range(1, 16):
            for j in range(4):
                child = parent & ~(1 << j)
                if child == parent or not child:
                    continue
                ids = [i for i in range(4) if child & (1 << i)]
                rr = [rows[tag, parent, n] for n in GRIDS]
                seq = np.array([r["b"] for r in rr])
                for i in (2, 1, 0):
                    if seq[i] @ seq[i + 1] < 0:
                        seq[i] *= -1
                trial = []
                for ni, n in enumerate(GRIDS[1:], start=1):
                    A = design[n]
                    bc = np.array(rows[tag, child, n]["b"])
                    # Child tangent directions are its left singular vectors above the minimizing one.
                    U, s, _ = linalg.svd(A[:, ids], full_matrices=False, lapack_driver="gesvd")
                    T = U[:, :-1]
                    v = A[:, j] - T @ (T.T @ A[:, j])
                    v -= T @ (T.T @ v)
                    d = linalg.norm(v)
                    tol = 64 * EPS * linalg.norm(A, 2)
                    u = v / d if d > tol else np.zeros(len(v))
                    obsproj = float(u @ (A @ bc))
                    parentproj = float(u @ (A @ seq[ni]))
                    signal = abs(obsproj)
                    dif = A - design[n // 2]
                    mx = float(u @ (dif @ seq[ni]))
                    co = d * abs(seq[ni, j] - seq[ni - 1, j])
                    noise = max(abs(mx), co, tol)
                    # Evaluate each increment and the residual in exactly the same resolving direction.
                    rec = dict(
                        time=tag,
                        n=n,
                        parent=parent,
                        child=child,
                        drop=j,
                        length=d,
                        child_signed_projection=obsproj,
                        parent_signed_projection=parentproj,
                        signal=signal,
                        noise=noise,
                        ratio=signal / noise,
                        coefficient_noise=co,
                        matrix_noise=abs(mx),
                        signed_matrix_increment=mx,
                        roundoff_scale=tol,
                        residual_vector_change=linalg.norm(dif @ seq[ni]),
                        full_matrix_change=linalg.norm(dif, 2),
                        eigen_unique=rr[ni]["minimizer_dimension"] == 1
                        and rows[tag, child, n]["minimizer_dimension"] == 1,
                        direction_resolved=d > tol,
                        b_aligned=seq[ni, j],
                        delta_b=seq[ni, j] - seq[ni - 1, j],
                    )
                    for key in ("matrix", "coefficient"):
                        rec[key + "_order"] = None
                        rec[key + "_richardson_scale"] = None
                    if ni >= 2:
                        prevdiff = design[n // 2] - design[n // 4]
                        for key, now, old in [
                            ("matrix", mx, float(u @ (prevdiff @ seq[ni]))),
                            (
                                "coefficient",
                                seq[ni, j] - seq[ni - 1, j],
                                seq[ni - 1, j] - seq[ni - 2, j],
                            ),
                        ]:
                            p = rate(old, now)
                            rec[key + "_order"] = p
                            if p is not None and p > 0 and old * now > 0:
                                rec[key + "_richardson_scale"] = (
                                    (1 if key == "matrix" else d)
                                    * abs(now)
                                    / np.expm1(p * np.log(2))
                                )
                    trial.append(rec)
                    edges.append(rec)
                b = seq[:, j]
                p1, p2 = rate(b[1], b[2]), rate(b[2], b[3])
                pc0, c0 = rich(*b[:3])
                pc1, c1 = rich(*b[1:])
                floor = trial[-1]["roundoff_scale"] / max(trial[-1]["length"], EPS)
                coherent = all(z["direction_resolved"] and z["eigen_unique"] for z in trial[-2:])
                high = all(z["ratio"] > 1 for z in trial[-2:]) and b[2] * b[3] > 0
                low = all(z["ratio"] <= 1 for z in trial[-2:])
                decreasing = bool(
                    b[1] * b[2] > 0
                    and b[2] * b[3] > 0
                    and p1 is not None
                    and p2 is not None
                    and min(p1, p2) > 0
                    and abs(p1 - p2) <= 0.6
                )
                continuum = bool(
                    c0 is not None and c1 is not None and abs(c1) <= max(abs(c1 - c0), floor)
                )
                numerical_zero = max(abs(b[1:])) <= floor
                verdict = "unresolved"
                if coherent and high:
                    verdict = "retain"
                elif coherent and low and ((decreasing and continuum) or numerical_zero):
                    verdict = "delete"
                row = dict(
                    time=tag,
                    parent=parent,
                    child=child,
                    drop=j,
                    status=verdict,
                    R64=trial[1]["ratio"],
                    R128=trial[2]["ratio"],
                    b16=b[0],
                    b32=b[1],
                    b64=b[2],
                    b128=b[3],
                    p32_64=p1,
                    p64_128=p2,
                    adjacent_slope_early=pc0,
                    adjacent_slope_late=pc1,
                    limit_early=c0,
                    limit_late=c1,
                    numerical_floor_b=floor,
                    check_decay=decreasing,
                    check_limits=continuum,
                    identifiable=coherent,
                )
                classes.append(row)
                decisions[parent, j] = verdict
        mandatory = sum(1 << j for j in range(4) if decisions[15, j] == "retain")
        reachable = {15}
        survivors = []
        for parent in sorted(range(1, 16), key=lambda m: -m.bit_count()):
            if parent not in reachable:
                continue
            can_delete = False
            for j in range(4):
                child = parent & ~(1 << j)
                if (parent, j) not in decisions or (child & mandatory) != mandatory:
                    continue
                verdict = decisions[parent, j]
                if verdict != "retain":
                    reachable.add(child)
                    can_delete |= verdict == "delete"
            if not can_delete:
                survivors.append(parent)
        for n in GRIDS:
            for mask in range(1, 16):
                r = rows[tag, mask, n]
                loss = r["dev_rms"] ** 2
                k = mask.bit_count() - 1
                baseline.append(
                    dict(
                        time=tag,
                        n=n,
                        mask=mask,
                        complexity=k,
                        loss=loss,
                        penalty_strength=1 / obs.sum(),
                        fixed_score=loss + k / obs.sum(),
                    )
                )
        last = [r for r in baseline if r["time"] == tag and r["n"] == 128]

        def winners(key):
            best = min(r[key] for r in last)
            return [r["mask"] for r in last if r[key] == best]

        paths.append(
            dict(
                time=tag,
                mandatory_mask=mandatory,
                reachable=sorted(reachable),
                methods=dict(
                    minimum_residual=winners("loss"),
                    fixed_penalty=winners("fixed_score"),
                    adaptive=sorted(survivors),
                ),
            )
        )
    assert len(edges) == 252 and len(classes) == 84 and len(baseline) == 180
    for f, data in [
        ("edges", edges),
        ("classifications", classes),
        ("matrix_differences", matdiff),
        ("baselines", baseline),
    ]:
        csvout(out / (f + ".csv"), data)
    save(out / "decisions.json", dict(methods=paths[0]["methods"], all_times=paths))
    save(
        out / "resources.json",
        dict(
            seconds=time.perf_counter() - start,
            peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        ),
    )


def run(inputs, out):
    out.mkdir(exist_ok=False, parents=True)
    fit(inputs, out / "fits")
    selection(out / "fits", inputs, out / "selection")
    return read(out / "selection" / "decisions.json")["methods"]["adaptive"]
