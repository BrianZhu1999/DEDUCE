"""Official DeepMoD neural fit/trimming cycle with generic multi-field calculus."""
from __future__ import annotations
import time

PROCESS_STARTED = time.monotonic()
import os

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "4"
import argparse, contextlib, inspect, json, random, resource, signal, sys, time, traceback
from pathlib import Path
import numpy as np
import torch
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
    observed_expression,
)

AUTHOR = Path(os.environ["DEDUCE_UPSTREAM"]) / "src"
sys.path.insert(0, str(AUTHOR))
from deepymod_torch.DeepMod import DeepMod
from deepymod_torch.network import Fitting
import deepymod_torch.training as author_training
from deepymod_torch.training import train_mse
from pretraining import train_mse_equivalent

# PyTorch repeatedly iterates optimizer parameters. Keep the author's second-cycle
# reset reusable instead of assigning an exhausted generator to the param group.
_training_source = inspect.getsource(author_training.train_deepmod).replace(
    "optimizer.param_groups[0]['params'] = model.parameters()",
    "optimizer.param_groups[0]['params'] = list(model.parameters())",
)
exec(
    compile(_training_source, str(AUTHOR / "deepymod_torch/training.py"), "exec"),
    author_training.__dict__,
)
train_deepmod = author_training.train_deepmod
# The author's MSE pretraining logger assumes one equation. Supply one zero
# regression/L1 value per target while retaining the MSE-only optimization.
_mse_source = inspect.getsource(author_training.train_mse).replace(
    "board.write(iteration, loss, loss_mse, [0], [0], coeff_vector_list, coeff_vector_scaled_list)",
    "board.write(iteration, loss, loss_mse, [0 for _ in loss_mse], [0 for _ in loss_mse], coeff_vector_list, coeff_vector_scaled_list)",
)
exec(compile(_mse_source, str(AUTHOR / "deepymod_torch/training.py"), "exec"), author_training.__dict__)
train_mse = author_training.train_mse


def _write_multifield_log(
    self, iteration, loss, loss_mse, loss_reg, loss_l1, coeff_vector_list, coeff_vector_scaled_list
):
    self.writer.add_scalar("Total loss", loss, iteration)
    for tag, values in [("MSE", loss_mse), ("Regression", loss_reg), ("L1", loss_l1)]:
        for i, value in enumerate(values):
            self.writer.add_scalar(tag + " " + str(i), value, iteration)
    for tag, vectors in [("coeff", coeff_vector_list), ("scaled_coeff", coeff_vector_scaled_list)]:
        for i, vector in enumerate(vectors):
            for j, value in enumerate(torch.unbind(vector)):
                self.writer.add_scalar(tag + " " + str(i) + " " + str(j), value, iteration)


author_training.Tensorboard.write = _write_multifield_log


def make_library(inputs, targets, axes, allfields, meta):
    mons = monomials(inputs, 3)
    mis = multiindices(len(axes), 4)
    asts = [x[1] for x in mons]
    names = [x[0] for x in mons]
    for mi in mis:
        for n in inputs:
            de = deriv_ast([n], mi, axes)
            dn = n + "_" + "".join(a * k for a, k in zip(axes, mi))
            for mn, me, ix in mons:
                asts.append(de if not ix else ["Mul", me, de])
                names.append(dn if not ix else mn + "*" + dn)
    first = [(n, a) for n in inputs for a in axes]
    for i, (n, a) in enumerate(first):
        for m, b in first[i:]:
            for mn, me, ix in mons:
                if len(ix) > 1:
                    continue
                ee = ["Mul", ["D" + a, [n]], ["D" + b, [m]]]
                asts.append(ee if not ix else ["Mul", me, ee])
                names.append(mn + "*" + n + "_" + a + "*" + m + "_" + b)
    coefficients = [f["name"] for f in meta["fields"] if f.get("role") == "observed_coefficient"]
    for c in coefficients:
        for power in (1, 2):
            ie = ["Div", ["Const", 1.0], [c] if power == 1 else ["Pow", [c], power]]
            prefix = c + "^(-" + str(power) + ")"
            asts.append(ie)
            names.append(prefix)
            for mi in mis:
                for n in inputs:
                    asts.append(["Mul", ie, deriv_ast([n], mi, axes)])
                    names.append(prefix + "*" + n + "_" + "".join(a * k for a, k in zip(axes, mi)))
            for i, (n, a) in enumerate(first):
                for m, b in first[i:]:
                    asts.append(["Mul", ie, ["Mul", ["D" + a, [n]], ["D" + b, [m]]]])
                    names.append(prefix + "*" + n + "_" + a + "*" + m + "_" + b)
    keep = admissible_columns(asts, meta)

    def library(inp):
        pred, co = inp
        fs = {n: pred[:, i : i + 1] for i, n in enumerate(allfields)}
        cache = {}

        def d(value, axis):
            return torch.autograd.grad(
                value, co, grad_outputs=torch.ones_like(value), create_graph=True, retain_graph=True
            )[0][:, axis : axis + 1]

        def deriv(n, mi):
            key = (n, tuple(mi))
            if key not in cache:
                if sum(mi) == 0:
                    cache[key] = fs[n]
                else:
                    j = next(i for i, k in enumerate(mi) if k)
                    prev = list(mi)
                    prev[j] -= 1
                    cache[key] = d(deriv(n, prev), j + 1)
            return cache[key]

        mv = []
        for _, _, ix in mons:
            v = torch.ones_like(pred[:, :1])
            for i in ix:
                v = v * fs[inputs[i]]
            mv.append(v)
        vals = mv.copy()
        for mi in mis:
            for n in inputs:
                dv = deriv(n, mi)
                for v in mv:
                    vals.append(v * dv)
        fv = []
        for n, a in first:
            mi = [0] * len(axes)
            mi[axes.index(a)] = 1
            fv.append(deriv(n, mi))
        for i, vi in enumerate(fv):
            for vj in fv[i:]:
                for (_, _, ix), v in zip(mons, mv):
                    if len(ix) <= 1:
                        vals.append(v * vi * vj)
        for c in coefficients:
            for power in (1, 2):
                # Positive observed material fields are fitted with a smooth
                # network; numerical denominator protection is recorded.
                inv = 1.0 / torch.where(abs(fs[c]) > 1e-6, fs[c], torch.ones_like(fs[c]) * 1e-6) ** power
                vals.append(inv)
                for mi in mis:
                    for n in inputs:
                        vals.append(inv * deriv(n, mi))
                for i, vi in enumerate(fv):
                    for vj in fv[i:]:
                        vals.append(inv * vi * vj)
        lhs = []
        for target in targets:
            v = observed_expression(target.get("expression", [target["field"]]), fs)
            for _ in range(target["time_order"]):
                v = d(v, 0)
            if target.get("multiplier"):
                v = v * fs[target["multiplier"]]
            lhs.append(v)
        return lhs, torch.cat(vals, dim=1)[:, keep]

    return library, [names[i] for i in keep], [asts[i] for i in keep]


def point_data(blocks, allfields, axes, n_samples, seed):
    rng = np.random.default_rng(seed)
    X = []
    Y = []
    for k, b in enumerate(blocks):
        coords = [b["coords"]["t"]] + [b["coords"][a] for a in axes]
        mesh = np.meshgrid(*coords, indexing="ij")
        shape = mesh[0].shape
        valid = np.ones_like(next(iter(b["fields"].values())), dtype=bool)
        for name in allfields:
            valid &= np.isfinite(b["fields"][name])
        available = np.flatnonzero(valid.ravel())
        if not len(available):
            raise ValueError(
                "No observed training rows in block " + str(b.get("source_block_id", b["trajectory"]))
            )
        ids = rng.choice(available, min(max(1, n_samples // len(blocks)), len(available)), replace=False)
        co = np.column_stack([v.ravel()[ids] for v in mesh])
        # Separate initial conditions are given a categorical input to the field approximator.
        onehot = np.zeros((len(ids), len(blocks)))
        onehot[:, k] = 1
        X.append(np.column_stack([co, onehot]))
        Y.append(np.column_stack([b["fields"][n].ravel()[ids] for n in allfields]))
    return np.concatenate(X), np.concatenate(Y)


def run_case(a, out):
    started = PROCESS_STARTED
    deadline = started + a.seconds - 8.0
    reserve = max(5.0, min(25.0, 0.2 * a.seconds))
    report = {
        "method": "DeepMoD",
        "case": a.case,
        "seed": a.seed,
        "status": "initializing",
        "equations": None,
        "adapter_sha256": sha(__file__),
        "wall_time_budget_seconds": a.seconds,
    }
    model = None

    def alarm(*_):
        raise TimeoutError("Wall-time budget reached")

    signal.signal(signal.SIGALRM, alarm)
    signal.setitimer(signal.ITIMER_REAL, max(0.01, deadline - time.monotonic() - reserve))
    try:
        meta, inputs, blocks, digests = read_inputs(a)
        axes = meta["spatial_axes"]
        fields = [x["name"] for x in meta["fields"]]
        lib, names, asts = make_library(inputs, meta["targets"], axes, fields, meta)
        random.seed(a.seed)
        np.random.seed(a.seed)
        torch.manual_seed(a.seed)
        torch.cuda.manual_seed_all(a.seed)
        model = DeepMod(
            n_in=1 + len(axes) + len(blocks["train"]),
            hidden_dims=[64] * 4,
            n_out=len(fields),
            library_function=lib,
            library_args={},
        )
        model.fit = Fitting(len(asts), len(meta["targets"]))
        model = model.cuda()
        xn, yn = point_data(blocks["train"], fields, axes, a.samples, a.seed)
        X = torch.tensor(xn, dtype=torch.float32, device="cuda", requires_grad=True)
        Y = torch.tensor(yn, dtype=torch.float32, device="cuda")
        opt = torch.optim.Adam(
            [
                {"params": model.network_parameters(), "lr": 1e-3},
                {"params": model.coeff_vector(), "lr": 5e-3},
            ]
        )
        progress = {
            "phase": "pretrain",
            "optimizer_steps": {"pretrain": 0, "joint_cycle_1": 0, "joint_cycle_2": 0},
            "wall_time_budget_seconds": a.seconds,
            "expected_optimizer_steps": {
                "pretrain": a.pretrain + 1,
                "joint_cycle_1": a.iterations + 1,
                "joint_cycle_2": a.iterations + 1,
            },
        }
        report["training_progress"] = progress
        last_checkpoint = [time.monotonic()]

        def current_equations():
            if not (
                progress["optimizer_steps"]["joint_cycle_1"]
                + progress["optimizer_steps"]["joint_cycle_2"]
            ):
                return None
            coefficients = [c.detach().cpu().numpy().ravel() for c in model.fit.coeff_vector]
            masks = [m.detach().cpu().numpy().ravel().astype(int) for m in model.fit.sparsity_mask]
            if not all(np.isfinite(c).all() for c in coefficients):
                return None
            eqs = []
            for c, mask in zip(coefficients, masks):
                cc = np.zeros(len(asts))
                cc[mask] = c
                eqs.append(terms(cc, asts, names))
            return eqs

        def record_step(optimizer, args, kwargs):
            phase = progress["phase"]
            progress["optimizer_steps"][phase] += 1
            if progress["optimizer_steps"][phase] % 100 == 0:
                save(out / "training_progress.json", progress)
            if time.monotonic() - last_checkpoint[0] >= 10:
                save(
                    out / "checkpoint.json",
                    {
                        **report,
                        "status": "training_checkpoint",
                        "equations": current_equations(),
                        "total_seconds": time.monotonic() - started,
                    },
                )
                last_checkpoint[0] = time.monotonic()

        opt.register_step_post_hook(record_step)
        native_train = author_training.train
        cycles = [0]

        def tracked_train(*args, **kwargs):
            cycles[0] += 1
            progress["phase"] = "joint_cycle_" + str(cycles[0])
            save(out / "training_progress.json", progress)
            return native_train(*args, **kwargs)

        author_training.train = tracked_train
        report.update(
            targets=meta["targets"],
            data_sha256=digests,
            library_names=names,
            library_asts=asts,
            configuration={
                "poly_degree": 3,
                "max_derivative": 4,
                "samples": len(X),
                "hidden": [64] * 4,
                "iterations_each_cycle": a.iterations,
                "pretrain": a.pretrain,
                "pretrain_derivative_diagnostics": "log steps only; identical MSE updates",
                "test_read": False,
                "trajectory_input": "categorical training-block indicator",
                "observation_mask": "sample only mask-valid finite observations; spatial and time derivatives from network autograd",
                "frozen_validation": "scored separately after coefficient freeze; no validation-dependent model choice",
            },
            official_components={f.name: sha(f) for f in AUTHOR.rglob("*.py")},
        )
        os.chdir(out)
        try:
            # Store autograd intermediates in host memory for multi-axis libraries.
            # Values and derivatives retain the original precision and loss.
            report["configuration"]["autograd_saved_on_cpu"] = len(axes) > 1
            with torch.autograd.graph.save_on_cpu(pin_memory=True) if len(
                axes
            ) > 1 else contextlib.nullcontext():
                train_mse_equivalent(model, X, Y, opt, a.pretrain, {})
                train_deepmod(model, X, Y, opt, a.iterations, {"l1": 1e-5})
            report["status"] = "completed"
        except TimeoutError:
            report["status"] = "budget_exhausted_with_current_model"
        signal.setitimer(signal.ITIMER_REAL, max(0.01, deadline - time.monotonic() - 1.0))
        if not (
            progress["optimizer_steps"]["joint_cycle_1"] + progress["optimizer_steps"]["joint_cycle_2"]
        ):
            report.update(
                status="pretraining_only_no_pde_candidate",
                equations=None,
                total_seconds=time.monotonic() - started,
            )
            torch.save(model.state_dict(), out / "model_state.pt")
            save(out / "result.json", report)
            return
        coefficients = [c.detach().cpu().numpy().ravel() for c in model.fit.coeff_vector]
        masks = [m.detach().cpu().numpy().ravel().astype(int) for m in model.fit.sparsity_mask]
        if not all(np.isfinite(c).all() for c in coefficients):
            report.update(
                status="numerical_breakdown",
                equations=None,
                nonfinite_coefficients=sum(int((~np.isfinite(c)).sum()) for c in coefficients),
                total_seconds=time.monotonic() - started,
            )
            torch.save(model.state_dict(), out / "model_state.pt")
            save(out / "result.json", report)
            return
        equations = []
        full = []
        for c, mask in zip(coefficients, masks):
            cc = np.zeros(len(asts))
            cc[mask] = c
            full.append(cc)
            equations.append(terms(cc, asts, names))
        report["equations"] = equations
        report["native_sparsity_threshold_completed"] = progress["phase"] == "joint_cycle_2"
        report["frozen_validation_deferred"] = True
        torch.save(model.state_dict(), out / "model_state.pt")
        report["max_gpu_memory_bytes"] = torch.cuda.max_memory_allocated()
    except TimeoutError:
        report.update(
            status="budget_exhausted_during_initialization_or_export", error=traceback.format_exc()
        )
        print(report["error"], flush=True)
    except Exception:
        report.update(status="adapter_or_environment_error", error=traceback.format_exc())
        print(report["error"], flush=True)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
    report["total_seconds"] = time.monotonic() - started
    report["max_host_memory_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    if "training_progress" in report:
        save(out / "training_progress.json", report["training_progress"])
    save(out / "result.json", report)
    print(
        json.dumps({"case": a.case, "status": report["status"], "seconds": report["total_seconds"]}),
        flush=True,
    )
