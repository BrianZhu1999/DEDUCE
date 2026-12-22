"""Author SGA-PDE trees/genetic operators/Train; generic observed-field evaluator."""
from __future__ import annotations
import os

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "4"
import argparse, ast, copy, inspect, json, math, random, signal, sys, time, traceback, types
from pathlib import Path
import numpy as np
from inputs import inputs as read_inputs, save, sha, derivative, target_values, score, admissible_columns

AUTHOR = Path(os.environ["DEDUCE_UPSTREAM"]) / "codes"
_author_module = ast.parse((AUTHOR / "configure.py").read_text())
_divide_definition = next(
    n for n in _author_module.body if isinstance(n, ast.FunctionDef) and n.name == "divide"
)
_division_namespace = {"np": np}
exec(
    compile(
        ast.Module(body=[_divide_definition], type_ignores=[]), str(AUTHOR / "configure.py"), "exec"
    ),
    _division_namespace,
)


def author_divide(up, down, eta=1e-10):
    # Evaluate the author function on a copy to keep observed/cached fields immutable.
    return _division_namespace["divide"](up, np.array(down, copy=True), eta=eta)


def pack(tr, depth=0, index=0):
    n = tr.tree[depth][index]
    if n.child_num == 0:
        if n.name == "0":
            return ["Const", 0.0]
        if n.name.startswith("d_"):
            _, name, axis = n.name.split("_")
            return ["D" + axis, [name]]
        return [n.name]
    ch = [pack(tr, depth + 1, n.child_st + j) for j in range(n.child_num)]
    if n.name in ("d", "d^2"):
        return ["D" + ch[1][0] * (1 if n.name == "d" else 2), ch[0]]
    if n.name in ("^2", "^3"):
        return ["Pow", ch[0], int(n.name[1:])]
    if n.name == "/":
        return ["ProtectedDivGlobal", ch[0], ch[1], 1e-10]
    return [{"+": "Add", "-": "Sub", "*": "Mul", "/": "Div"}[n.name], *ch]


def evaluate(ex, b, meta, cache):
    key = json.dumps(ex)
    if key in cache:
        return cache[key]
    op = ex[0]
    fs = b["fields"]
    shape = next(iter(fs.values())).shape
    if len(ex) == 1:
        if op in fs:
            v = fs[op]
        else:
            axis = meta["spatial_axes"].index(op) + 1
            sh = [1] * len(shape)
            sh[axis] = len(b["coords"][op])
            v = np.broadcast_to(b["coords"][op].reshape(sh), shape)
    elif op == "Const":
        v = np.full(shape, ex[1])
    elif op.startswith("D") and op != "Div":
        axis = op[1]
        v = derivative(
            evaluate(ex[1], b, meta, cache),
            b["coords"][axis],
            len(op) - 1,
            meta["spatial_axes"].index(axis) + 1,
            meta["boundary"].get(axis) == "periodic",
        )
    else:
        left = evaluate(ex[1], b, meta, cache)
        right = ex[2] if op == "Pow" else evaluate(ex[2], b, meta, cache)
        if op in ("Div", "ProtectedDivZero"):
            right = np.where(right == 0, ex[3] if op == "ProtectedDivZero" else 1e-10, right)
        if op == "ProtectedDivGlobal":
            v = author_divide(left, right, ex[3])
        else:
            v = {
                "Add": np.add,
                "Sub": np.subtract,
                "Mul": np.multiply,
                "Div": np.divide,
                "ProtectedDivZero": np.divide,
                "Pow": np.power,
            }[op](left, right)
    cache[key] = v
    return v


def masks(blocks, meta, seed, max_rows=24000):
    rng = np.random.default_rng(seed)
    out = []
    for b in blocks:
        shape = next(iter(b["fields"].values())).shape
        mask = np.zeros(shape, bool)
        sl = [slice(5, -5) if shape[0] > 12 else slice(None)]
        for n in shape[1:]:
            sl.append(slice(int(0.1 * n), int(0.9 * n)))
        mask[tuple(sl)] = True
        idx = np.flatnonzero(mask.ravel())
        out.append(np.sort(rng.choice(idx, min(len(idx), max_rows), replace=False)))
    return out


def run_target(target, qi, meta, inputs, blocks, seed, seconds, generations, out):
    np.random.seed(seed)
    random.seed(seed)
    cfg = types.ModuleType("configure")
    cfg.seed = seed
    cfg.aic_ratio = 1
    sys.modules["configure"] = cfg
    data = types.ModuleType("Data_generator")
    data.u = np.zeros((2, 2))
    data.x = np.arange(2.0)
    data.t = np.arange(2.0)
    sys.modules["Data_generator"] = data
    finder = types.ModuleType("PDE_find")
    src = (AUTHOR / "PDE_find.py").read_text().replace("if biginds != []:", "if len(biginds) != 0:")
    exec(compile(src, str(AUTHOR / "PDE_find.py"), "exec"), finder.__dict__)
    sys.modules["PDE_find"] = finder
    setup = types.ModuleType("setup")
    dummy = np.zeros((2, 2))
    axes = meta["spatial_axes"]

    def div(a, b):
        return author_divide(a, b)

    def d(*a):
        return dummy

    ops = [
        ["+", 2, np.add],
        ["-", 2, np.subtract],
        ["*", 2, np.multiply],
        ["/", 2, div],
        ["d", 2, d],
        ["d^2", 2, d],
        ["^2", 1, np.square],
        ["^3", 1, lambda u: u**3],
    ]
    leaves = [[n, 0, dummy] for n in inputs + axes + ["0"]] + [
        ["d_" + n + "_" + a, 0, dummy] for n in inputs for a in axes
    ]
    table = lambda rows: np.asarray(rows, dtype=object)
    setup.__dict__.update(
        np=np,
        math=math,
        random=random,
        isfunction=inspect.isfunction,
        simple_mode=len(axes) == 1,
        see_tree=None,
        u=dummy,
        x=dummy,
        t=dummy,
        ux=dummy,
        ut=dummy,
        dx=1.0,
        dt=1.0,
        n=2,
        m=2,
        zeros=dummy,
        ALL=table(ops + leaves),
        OPS=table(ops),
        ROOT=table(ops[2:]),
        OP1=table(ops[-2:]),
        OP2=table(ops[:6]),
        VARS=table(leaves),
        den=table([[a, 0, dummy] for a in axes]),
        default_terms=np.empty((4, 0)),
        default_names=[],
        num_default=0,
        pde_lib=[],
        err_lib=[],
    )
    sys.modules["setup"] = setup
    sys.path.insert(0, str(AUTHOR))
    for module in ("tree", "pde", "sga"):
        sys.modules.pop(module, None)
    import pde, sga

    trmask = masks(blocks["train"], meta, seed)
    vmask = masks(blocks["validation"], meta, seed + 5000)
    y = np.concatenate([target_values(b, target).ravel()[m] for b, m in zip(blocks["train"], trmask)])
    w = np.concatenate(
        [target_values(b, target).ravel()[m] for b, m in zip(blocks["validation"], vmask)]
    )
    candidates = []
    seen = set()
    start = time.perf_counter()

    def fitted(eq, is_term=False):
        elems = eq if is_term else eq.elements
        expressions = [[n] for n in inputs] + [pack(t) for t in elems]
        admissible = admissible_columns(expressions, meta)
        try:
            X = []
            for b, m in zip(blocks["train"], trmask):
                cache = {}
                X.append(
                    np.column_stack([evaluate(ex, b, meta, cache).ravel()[m] for ex in expressions])
                )
            X = np.concatenate(X)
            keep = np.isfinite(X).all(0) & (np.linalg.norm(np.nan_to_num(X), axis=0) > 1e-12)
            keep &= np.isin(np.arange(X.shape[1]), admissible)
            if not keep.any():
                return (
                    (elems, np.zeros((len(expressions), 1)))
                    if is_term
                    else (np.inf, np.zeros((len(expressions), 1)))
                )
            c, loss, mse, aic = finder.Train(X[:, keep], y[:, None], 0, 1, 1)
            full = np.zeros(len(expressions))
            full[keep] = np.asarray(c).ravel()
            terms = [
                {"coefficient": float(c), "expression": ex} for c, ex in zip(full, expressions) if c != 0
            ]

            key = json.dumps(terms)
            if np.isfinite(aic) and key not in seen:
                seen.add(key)
                candidates.append({"training_aic": float(aic), "equation": terms})
            if is_term:
                return elems, full[:, None]
            return max(float(aic), -99.999), full[:, None]
        except (np.linalg.LinAlgError, FloatingPointError, ValueError):
            return (
                (elems, np.zeros((len(expressions), 1)))
                if is_term
                else (np.inf, np.zeros((len(expressions), 1)))
            )

    pde.evaluate_mse = sga.evaluate_mse = fitted

    def stop(*_):
        raise TimeoutError("Discovery budget reached")

    signal.signal(signal.SIGALRM, stop)
    signal.alarm(max(1, int(seconds)))
    status = "completed"
    generation = 0
    try:
        pop = sga.SGA(num=20, depth=5, width=8, p_var=0.5, p_rep=1.0, p_mute=0.3, p_cro=0.5)
        for generation in range(1, generations + 1):
            pop.cross_over(0.5)
            pop.eqs, pop.mses = pop.eqs[:20], pop.mses[:20]
            pop.change(0.3, 1.0)
            pop.eqs, pop.mses = pop.eqs[:20], pop.mses[:20]
            print(
                json.dumps(
                    {
                        "target": qi,
                        "generation": generation,
                        "best_training_aic": pop.the_best()[1],
                        "candidates": len(candidates),
                    }
                ),
                flush=True,
            )
    except TimeoutError:
        status = "budget_exhausted"
    finally:
        signal.alarm(0)
    ranked = sorted(candidates, key=lambda x: x["training_aic"])[:100]
    for candidate in ranked:
        try:
            pred = []
            for b, m in zip(blocks["validation"], vmask):
                cache = {}
                p = sum(
                    t["coefficient"] * evaluate(t["expression"], b, meta, cache)
                    for t in candidate["equation"]
                )
                pred.append(p.ravel()[m])
            prediction = np.concatenate(pred)
            mse = float(np.mean((prediction - w) ** 2))
            candidate["validation_aic"] = 2 * len(candidate["equation"]) + 2 * np.log(max(mse, 1e-300))
            candidate["validation_relative_mse"] = score(w, prediction, 0)[1]
        except Exception:
            candidate["validation_aic"] = float("inf")
    valid = [c for c in ranked if np.isfinite(c["validation_aic"])]
    best = min(valid, key=lambda x: x["validation_aic"]) if valid else None
    save(out / f"candidates_target{qi}.json", ranked)
    return best, {
        "status": status,
        "generations": generation,
        "unique_candidates": len(candidates),
        "seconds": time.perf_counter() - start,
    }


def run_case(a, out):
    start = time.perf_counter()
    report = {
        "method": "SGA-PDE",
        "case": a.case,
        "seed": a.seed,
        "equations": None,
        "adapter_sha256": sha(__file__),
    }
    try:
        meta, inputs, blocks, digests = read_inputs(a)
        best = []
        runs = []
        for qi, target in enumerate(meta["targets"]):
            b, r = run_target(
                target,
                qi,
                meta,
                inputs,
                blocks,
                a.seed + qi * 1000,
                a.seconds / len(meta["targets"]),
                a.generations,
                out,
            )
            best.append(b)
            runs.append(r)
        exhausted = any(r["status"] == "budget_exhausted" for r in runs)
        status = (
            ("budget_exhausted_with_candidate" if all(best) else "budget_exhausted_partial")
            if exhausted
            else ("completed" if all(best) else "no_valid_candidate")
        )
        report.update(
            status=status,
            equations=[b["equation"] if b else None for b in best],
            selected=best,
            target_runs=runs,
            targets=meta["targets"],
            data_sha256=digests,
            source_sha256={p.name: sha(p) for p in AUTHOR.glob("*.py")},
            configuration={
                "population": 20,
                "depth": 5,
                "max_terms": 8,
                "default_candidates": inputs,
                "generations": a.generations,
                "test_read": False,
                "selection": "top 100 training AIC candidates, then validation AIC with frozen coefficients",
                "division_semantics": "native divide: while any denominator equals zero, add 1e-10 to the entire denominator array; input copy protects cached values",
            },
            adaptations=[
                "generic multidimensional observed-field evaluator",
                "all observed fields as optional linear terms",
                "all first spatial derivatives as leaves",
                "author tree crossover/mutation and Train retained",
                "fitness floor -99.999 avoids upstream initialization rejection of exact fits",
            ],
        )
    except Exception:
        report.update(status="adapter_or_environment_error", error=traceback.format_exc())
        print(report["error"], flush=True)
    report["total_seconds"] = time.perf_counter() - start
    save(out / "result.json", report)
