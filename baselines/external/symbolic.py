"""Connect DISCOVER to the scalar observations and their spatial derivatives."""
from __future__ import annotations
import os

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "4"
os.environ["TF_NUM_INTEROP_THREADS"] = "1"
os.environ["TF_NUM_INTRAOP_THREADS"] = "4"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import argparse, hashlib, inspect, json, signal, subprocess, sys, time, traceback
from pathlib import Path
import numpy as np
from inputs import inputs as read_inputs, save, sha, derivative, target_values, admissible_columns

AUTHOR = Path(os.environ["DEDUCE_UPSTREAM"])


class DiscoveryBudgetReached(BaseException):
    """Exit native broad Exception handlers while preserving the sampled cache."""


def ast_tokens(tokens, inputs, axes):
    tok = tokens.pop(0)
    name = tok.name
    children = [ast_tokens(tokens, inputs, axes) for _ in range(tok.arity)]
    if tok.state_var is not None:
        return [inputs[tok.state_var]]
    if tok.input_var is not None:
        return [axes[tok.input_var]]
    if name in ("add", "sub", "mul", "div", "sin", "cos", "exp", "log"):
        return [
            {
                "add": "Add",
                "sub": "Sub",
                "mul": "Mul",
                "div": "Div",
                "sin": "Sin",
                "cos": "Cos",
                "exp": "Exp",
                "log": "Log",
            }[name]
        ] + children
    if name in ("n2", "n3", "n4"):
        return ["Pow", children[0], int(name[1:])]
    if name.startswith("diff"):
        return ["D" + children[1][0] * (1 if name == "diff" else int(name[4:])), children[0]]
    raise ValueError("Unknown native token " + name)


def prepare(blocks, meta, inputs, target):
    us = [[] for n in inputs]
    ys = []
    for b in blocks:
        for i, n in enumerate(inputs):
            us[i].append(np.moveaxis(b["fields"][n], 0, -1))
        ys.append(np.moveaxis(target_values(b, target), 0, -1))
    u = [np.concatenate(x, axis=-1) for x in us]
    y = np.concatenate(ys, axis=-1)
    shape = u[0].shape
    xs = []
    for i, a in enumerate(meta["spatial_axes"]):
        sh = [1] * len(shape)
        sh[i] = shape[i]
        xs.append(np.broadcast_to(blocks[0]["coords"][a].reshape(sh), shape))
    return u, xs, y.reshape(-1, 1)


def worker(args, out):
    meta, inputs, blocks, digests = read_inputs(args)
    axes = meta["spatial_axes"]
    target = meta["targets"][args.target]
    beg = time.time()
    report = {
        "method": "DISCOVER",
        "case": args.case,
        "seed": args.seed,
        "target": target,
        "equation": None,
        "status": "initializing",
        "data_sha256": digests,
        "adapter_sha256": sha(__file__),
    }
    sys.path.insert(0, str(AUTHOR / "dso"))
    os.chdir(out)
    import tensorflow as tf
    import commentjson
    import dso.task.pde.pde as pde_module
    import dso.functions as functions
    from dso.program import Program
    from dso.core_pde import DeepSymbolicOptimizer_PDE
    from dso.library import Token
    import dso.execute as execute_module
    import dso.stridge as stridge_module
    import dso.program as program_module
    import dso.train as training_module
    import dso.core_pde as core_module

    # Native debugger traps intercept the wall-time signal. Invalid expressions
    # receive the author's invalid flag; the time budget reaches this worker.
    exsource = inspect.getsource(execute_module.python_execute).replace(
        "import pdb;pdb.set_trace()", "raise"
    )
    exec(compile(exsource, str(AUTHOR / "dso/dso/execute.py"), "exec"), execute_module.__dict__)
    stridge_module.python_execute = execute_module.python_execute
    original_unsafe = stridge_module.unsafe_execute

    def checked_execute(traversal, u, x):
        try:
            result = original_unsafe(traversal, u, x)
            if result[0] is None or not np.isfinite(result[0]).all():
                return np.zeros_like(u[0]), True, "nonfinite", "nonfinite"
            return result
        except TimeoutError:
            raise
        except Exception as error:
            return np.zeros_like(u[0]), True, "invalid_expression", type(error).__name__

    program_module.unsafe_execute = checked_execute
    # A batch with no positive valid reward contributes no policy gradient.
    learnsource = inspect.getsource(training_module.learn).replace(
        "        r_max = np.max(r_full_valid)",
        "        if len(r_full_valid)==0: continue\n        r_max = np.max(r_full_valid)",
    )
    exec(compile(learnsource, str(AUTHOR / "dso/dso/train.py"), "exec"), training_module.__dict__)
    core_module.learn = training_module.learn
    # The native variance denominator vanishes for a spatially constant source.
    # Use its squared magnitude in that degenerate case, uniformly for all data.
    metric_source = inspect.getsource(pde_module.make_pde_metric)
    metric_source = metric_source.replace(
        "np.var(y)",
        "(np.var(y) if np.var(y)>np.finfo(float).eps*max(np.mean(y**2),1.) else max(np.mean(y**2),np.finfo(float).eps))",
    )
    exec(compile(metric_source, str(AUTHOR / "dso/dso/task/pde/pde.py"), "exec"), pde_module.__dict__)
    tu, tx, ty = prepare(blocks["train"], meta, inputs, target)
    vu, vx, vy = prepare(blocks["validation"], meta, inputs, target)

    # Every derivative token receives the coordinate token's dimension index.
    def make_diff(order):
        def fn(u, coord, dim):
            axis = int(dim) - 1
            co = blocks["train"][0]["coords"][axes[axis]]
            return derivative(u, co, order, axis, meta["boundary"].get(axes[axis]) == "periodic")

        return fn

    for order in (1, 2, 3, 4):
        name = "diff" if order == 1 else "diff" + str(order)
        functions.function_map[name] = Token(make_diff(order), name, arity=2, complexity=order + 1)

    def loader(*a, **kw):
        return tu, tx, np.arange(tu[0].shape[-1]), ty, None, len(axes), [None], len(inputs)

    pde_module.load_data = loader
    original = tf.Session

    def session(*a, **kw):
        kw.setdefault(
            "config",
            tf.ConfigProto(
                intra_op_parallelism_threads=4, inter_op_parallelism_threads=1, device_count={"GPU": 0}
            ),
        )
        return original(*a, **kw)

    tf.Session = session
    cfg = commentjson.loads((AUTHOR / "dso/dso/config/MODE1/config_pde_Burgers.json").read_text())
    cfg["experiment"].update(seed=args.seed + args.target * 1000, logdir=str(out / "official_logs"))
    cfg["task"].update(
        dataset="unified_clean",
        threshold=0.0,
        function_set=["add", "mul", "div", "diff", "diff2", "diff3", "diff4", "n2", "n3"],
    )
    cfg["training"].update(
        n_samples=args.samples,
        early_stopping=False,
        n_cores_batch=1,
        save_summary=False,
        save_pareto_front=False,
        hof=100,
    )
    cfg["prior"]["repeat"]["max_"] = 8
    cp = out / "config.json"
    save(cp, cfg)

    def alarm(*a):
        raise DiscoveryBudgetReached("Discovery wall-time budget reached")

    signal.signal(signal.SIGALRM, alarm)
    signal.alarm(max(1, args.seconds - int(time.time() - beg)))
    model = None
    try:
        model = DeepSymbolicOptimizer_PDE(str(cp))
        model.train()
        report["status"] = "completed"
    except DiscoveryBudgetReached:
        report["status"] = "budget_exhausted"
    except Exception:
        report.update(status="search_error", error=traceback.format_exc())
        print(report["error"], flush=True)
    finally:
        signal.alarm(0)
    ranked = sorted(
        [
            p
            for p in Program.cache.values()
            if "r_ridge" in p.__dict__ and np.isfinite(p.__dict__["r_ridge"])
        ],
        key=lambda p: p.__dict__["r_ridge"],
        reverse=True,
    )[:100]
    candidates = []
    signal.alarm(60)
    for p in ranked:
        try:
            _, rhs, c = p.execute(tu, tx, ty)
            if p.invalid or rhs is None:
                continue
            val = p.execute_terms(vu, vx)
            if not isinstance(val, list) or len(val) != len(c):
                continue
            eq = [
                {"coefficient": float(ci), "expression": ast_tokens(list(toks), inputs, axes)}
                for ci, toks in zip(c, p.STRidge.terms_token)
            ]
            keep = admissible_columns([t["expression"] for t in eq], meta)
            if len(keep) != len(eq):
                continue

            prediction = np.column_stack(val) @ np.asarray(c)
            if not np.isfinite(prediction).all():
                continue
            pred = prediction.reshape(-1, 1)
            mse = float(np.mean((pred - vy) ** 2) / max(np.mean(vy**2), 1e-30))
            reward = float(Program.task.metric(vy, pred, len(c)))
            candidates.append(
                {
                    "equation": eq,
                    "validation_relative_mse": mse,
                    "validation_reward": reward,
                    "n_terms": len(eq),
                    "traversal": str(p),
                }
            )
        except DiscoveryBudgetReached:
            report["export_budget_exhausted"] = True
            break
        except Exception as e:
            print("EXPORT", repr(e), flush=True)
    signal.alarm(0)
    candidates.sort(key=lambda r: (-r["validation_reward"], r["n_terms"]))
    save(out / "candidates.json", candidates)
    if candidates:
        report.update(candidates[0])
        report["equation"] = candidates[0]["equation"]
    report.update(
        unique_sampled_programs=len(Program.cache),
        total_seconds=time.time() - beg,
        configuration=cfg,
        author_core=sha(AUTHOR / "dso/dso/core_pde.py"),
        selection="validation reward on independent trajectories",
    )
    save(out / "result.json", report)
    if model is not None and model.sess is not None:
        model.sess.close()


run_case = worker
