"""Genetic programming with coefficient fitting by time integration (Cohen et al., 2024)."""
from __future__ import annotations
import argparse, contextlib, copy, hashlib, json, math, operator, os
import random, sys, time, warnings
from pathlib import Path
import casadi as ca
import numpy as np
import scipy.sparse as sp
import sympy as sy
from scipy.optimize import least_squares
from deap import base, creator, gp, tools


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def matrix(n, dx, order, periodic):
    offsets, values = {
        1: ([-1, 1], [-0.5, 0.5]),
        2: ([-1, 0, 1], [1.0, -2.0, 1.0]),
        3: ([-2, -1, 1, 2], [-0.5, 1.0, -1.0, 0.5]),
    }[order]
    rows, cols, vals = [], [], []
    for i in range(n):
        if not periodic and (i < 2 or i > n - 3):
            # Boundary nodes themselves are fixed by zero RHS. Adjacent rows
            # use polynomial-exact one-sided/central Fornberg weights.
            js = np.arange(min(5, n)) if i < 2 else np.arange(max(0, n - 5), n)
            a = (js - i).astype(float)
            V = np.vstack([a**k for k in range(len(js))])
            b = np.zeros(len(js))
            b[order] = math.factorial(order)
            w = np.linalg.solve(V, b)
            rows.extend([i] * len(js))
            cols.extend(js.tolist())
            vals.extend((w / dx**order).tolist())
        else:
            for off, val in zip(offsets, values):
                j = (i + off) % n if periodic else i + off
                if 0 <= j < n:
                    rows.append(i)
                    cols.append(j)
                    vals.append(val / dx**order)
    return ca.DM(sp.csc_matrix((vals, (rows, cols)), shape=(n, n)))


def parse_tree(tree):
    # Exact symbolic expansion canonicalizes +-*/polynomial syntax but does
    # not provide true PDE terms. GP tree variation creates every expression.
    u, ux, uxx, uxxx = sy.symbols("u ux uxx uxxx")
    env = {
        "u": u,
        "u2": u * u,
        "ux": ux,
        "uxx": uxx,
        "uxxx": uxxx,
        "add": operator.add,
        "sub": operator.sub,
        "mul": operator.mul,
    }
    expr = sy.expand(eval(str(tree), {"__builtins__": {}}, env))
    if expr == 0:
        return (), ()
    poly = sy.Poly(expr, u, ux, uxx, uxxx)
    mon = tuple(sorted(m for m, c in poly.terms() if c != 0))
    # Split all polynomial terms into independently fitted coefficients. The
    # removal of redundant parameter products is an explicit implementation
    # change from the paper's nested positive parameter insertion.
    return mon, tuple(poly.coeff_monomial(m) for m in mon)


def ast(m):
    atoms = [["u"], ["Dx", ["u"]], ["Dxx", ["u"]], ["Dxxx", ["u"]]]
    leaves = [copy.deepcopy(a) for a, p in zip(atoms, m) for _ in range(p)]
    out = leaves[0] if leaves else ["1"]
    for a in leaves[1:]:
        out = ["Mul", out, a]
    return out


class Fitter:
    def __init__(self, train, valid, periodic, deadline, out, max_nfev=20):
        self.U = np.asarray(train["u"])
        self.x = np.asarray(train["x"])
        self.t = np.asarray(train["t"])
        self.V = np.asarray(valid["u"])
        self.vt = np.asarray(valid["t"])
        self.periodic = periodic
        self.deadline = deadline
        self.out = out
        n = len(self.x)
        dx = float(np.mean(np.diff(self.x)))
        self.mats = [matrix(n, dx, j, periodic) for j in [1, 2, 3]]
        self.calls = 0
        self.integrations = 0
        self.cache = {}
        self.max_nfev = max_nfev
        self.best = None
        self.bestscore = math.inf
        self.scale = max(float(np.sqrt(np.mean(self.U[1:] ** 2))), 1e-8)
        self.log = (out / "candidates.jsonl").open("a", encoding="utf8")

    def make(self, mon, times):
        n = len(self.x)
        k = len(mon)
        y = ca.SX.sym("state", n)
        p = ca.SX.sym("coefficient", k)
        bases = [y] + [D @ y for D in self.mats]
        rhs = ca.SX.zeros(n)
        for j, m in enumerate(mon):
            term = ca.SX.ones(n)
            for a, power in zip(bases, m):
                if power:
                    term *= a**power
            rhs += p[j] * term
        if not self.periodic:
            rhs[0] = 0
            rhs[-1] = 0
        opts = {
            "abstol": 1e-7,
            "reltol": 1e-6,
            "max_num_steps": 3000,
            "linear_solver": "csparse",
            "disable_internal_warnings": True,
            "regularity_check": True,
            "error_on_fail": True,
        }
        integ = ca.integrator(
            "forward",
            "cvodes",
            {"x": y, "p": p, "ode": rhs},
            float(self.t[0]),
            list(map(float, times)),
            opts,
        )
        q = ca.MX.sym("q", k)
        pred = integ(x0=self.U[0], p=q)["xf"].T
        fn = ca.Function("predict", [q], [pred])
        return fn

    def score(self, tree):
        if time.monotonic() > self.deadline:
            raise TimeoutError("run budget")
        try:
            mon, _ = parse_tree(tree)
        except Exception:
            return (1e100,)
        if not mon or len(mon) > 8 or any(sum(m) > 6 for m in mon):
            return (1e100,)
        if mon in self.cache:
            return (self.cache[mon]["bic"],)
        started = time.monotonic()
        self.calls += 1
        rec = {"candidate": self.calls, "tree": str(tree), "monomials": mon, "parameters": len(mon)}
        try:
            fn = self.make(mon, self.t[1:])
            obs = self.U[1:]
            failures = 0

            # All fitted residuals compare integrated state values to observed
            # state values. There is no u_t target or derivative regression.
            def fun(p):
                nonlocal failures
                if time.monotonic() > self.deadline:
                    raise TimeoutError("run budget")
                if time.monotonic() - started > 30:
                    raise TimeoutError("candidate budget")
                self.integrations += 1
                try:
                    pred = np.asarray(fn(p))
                    if not np.all(np.isfinite(pred)) or np.max(np.abs(pred)) > 1e6:
                        raise ValueError("divergence")
                    return ((pred - obs) / self.scale).ravel()
                except TimeoutError:
                    raise
                except Exception:
                    failures += 1
                    return np.full(obs.size, 1e4)

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fit = least_squares(
                    fun,
                    np.zeros(len(mon)),
                    bounds=(-100, 100),
                    method="trf",
                    max_nfev=self.max_nfev,
                    ftol=1e-7,
                    xtol=1e-7,
                    gtol=1e-7,
                    diff_step=None,
                )
            r = fun(fit.x)
            mse = float(np.mean(r * r)) * self.scale**2
            n = obs.size
            bic = n * np.log(max(mse, 1e-30)) + len(mon) * np.log(n)
            if failures and np.max(np.abs(r)) >= 1e4:
                raise RuntimeError("no valid final forward solution")
            rec.update(
                bic=float(bic),
                mse=mse,
                coefficients=fit.x.tolist(),
                status="ok",
                optimizer_success=bool(fit.success),
                nfev=fit.nfev,
                failed_integrations=failures,
            )
        except TimeoutError as e:
            rec.update(status="candidate_timeout", bic=1e100, error=str(e))
        except Exception as e:
            rec.update(status="solver_or_optimizer_failure", bic=1e100, error=str(e)[-1600:])
        rec["elapsed_seconds"] = time.monotonic() - started
        self.cache[mon] = rec
        self.log.write(json.dumps(rec) + "\n")
        self.log.flush()
        if rec["bic"] < self.bestscore:
            self.best = rec
            self.bestscore = rec["bic"]
            (self.out / "best_training.json").write_text(json.dumps(rec, indent=2))
        return (rec["bic"],)

    def validate(self):
        candidates = sorted(
            [r for r in self.cache.values() if r["status"] == "ok"], key=lambda r: r["bic"]
        )[:10]
        for rec in candidates:
            try:
                fn = self.make(tuple(map(tuple, rec["monomials"])), self.vt)
                pred = np.asarray(fn(rec["coefficients"]))
                err = float(np.mean((pred - self.V) ** 2))
                rec["validation_mse"] = err if np.isfinite(err) else 1e100
            except Exception as e:
                rec["validation_mse"] = 1e100
                rec["validation_failure"] = str(e)[-400:]
        good = [r for r in candidates if r.get("validation_mse", 1e100) < 1e99]
        if not good:
            return None, candidates
        return min(good, key=lambda r: r["validation_mse"]), candidates


class Multi(Fitter):
    def make(self, mon, times):
        # Each column is a separate IVP. CasADi horizontally concatenates the full output block of each IVP.
        states = self.V if times is self.vt else self.U
        train = self.U
        self.U = states
        try:
            fn = super().make(mon, times)
        finally:
            self.U = train
        return (
            lambda p: np.asarray(fn(p))
            .reshape(states.shape[2], len(times), len(self.x))
            .transpose(1, 2, 0)
        )


def run_case(args, out):
    from inputs import inputs

    _, _, blocks, digest_data = inputs(args)

    def trajectories(group):
        rows = blocks[group]
        return dict(**rows[0]["coords"], u=np.stack([b["fields"]["u"] for b in rows], axis=-1))

    train, valid = trajectories("train"), trajectories("validation")
    args.population = 100
    args.generations = 10
    args.max_nfev = 20
    args.budget = args.seconds
    random.seed(args.seed)
    np.random.seed(args.seed)
    periodic = True
    pset = gp.PrimitiveSet("PDE", 5)
    pset.renameArguments(ARG0="u", ARG1="u2", ARG2="ux", ARG3="uxx", ARG4="uxxx")
    pset.addPrimitive(operator.add, 2)
    pset.addPrimitive(operator.sub, 2)
    pset.addPrimitive(operator.mul, 2)
    if not hasattr(creator, "PIGPFitness"):
        creator.create("PIGPFitness", base.Fitness, weights=(-1.0,))
    if not hasattr(creator, "PIGPTree"):
        creator.create("PIGPTree", gp.PrimitiveTree, fitness=creator.PIGPFitness)
    tb = base.Toolbox()
    tb.register("expr", gp.genHalfAndHalf, pset=pset, min_=0, max_=3)
    tb.register("individual", tools.initIterate, creator.PIGPTree, tb.expr)
    tb.register("population", tools.initRepeat, list, tb.individual)
    tb.register("select", tools.selTournament, tournsize=3)
    tb.register("mate", gp.cxOnePoint)
    tb.register("expr_mut", gp.genFull, min_=0, max_=2)
    tb.register("mutate", gp.mutUniform, expr=tb.expr_mut, pset=pset)
    tb.decorate("mate", gp.staticLimit(key=operator.attrgetter("height"), max_value=5))
    tb.decorate("mutate", gp.staticLimit(key=operator.attrgetter("height"), max_value=5))
    start = time.monotonic()
    fitter = Multi(train, valid, periodic, start + args.budget, out, args.max_nfev)
    pop = tb.population(n=args.population)
    hall = tools.HallOfFame(10)
    history = []
    status = "complete_generations"
    generation = -1
    try:
        for generation in range(args.generations + 1):
            for ind in pop:
                if not ind.fitness.valid:
                    ind.fitness.values = fitter.score(ind)
            hall.update(pop)
            h = {
                "generation": generation,
                "evaluated_unique": fitter.calls,
                "best_bic": float(hall[0].fitness.values[0]),
                "elapsed_seconds": time.monotonic() - start,
            }
            history.append(h)
            print(json.dumps(h), flush=True)
            if generation == args.generations:
                break
            children = list(map(copy.deepcopy, tb.select(pop, len(pop))))
            for a, b in zip(children[::2], children[1::2]):
                if random.random() < 0.6:
                    tb.mate(a, b)
                    del a.fitness.values
                    del b.fitness.values
            for ind in children:
                if random.random() < 0.2:
                    tb.mutate(ind)
                    del ind.fitness.values
            pop = children
    except TimeoutError:
        status = "time_budget_exhausted"
    search_seconds = time.monotonic() - start
    selected, hof = fitter.validate()
    equations = None
    if selected:
        equations = [
            {"coefficient": float(c), "expression": ast(m)}
            for m, c in zip(selected["monomials"], selected["coefficients"])
        ]
    config = {
        "population": args.population,
        "generations": args.generations,
        "crossover": 0.6,
        "mutation": 0.2,
        "tournament_size": 3,
        "max_tree_height": 5,
        "coefficient_bounds": [-100, 100],
        "initial_coefficients": "zero",
        "max_nfev": args.max_nfev,
        "candidate_wall_budget_seconds": 30,
        "grammar_atoms": ["u", "u^2", "u_x", "u_xx", "u_xxx"],
        "grammar_operators": ["add", "sub", "mul"],
        "fit": "PDE-forward least_squares trf",
        "selection": "training BIC top10 then validation state MSE",
        "spatial_solver": "central finite difference on full original grid",
        "integrator": "CasADi CVODES BDF abstol1e-7 reltol1e-6",
        "budget_seconds": args.budget,
    }
    result = {
        "status": status if selected else "no_valid_model",
        "method": "PIGP (paper-workflow reimplementation)",
        "case": args.case,
        "seed": args.seed,
        "equations": equations,
        "source_sha256": digest(__file__),
        "data_sha256": digest_data,
        "config": config,
        "search_seconds": search_seconds,
        "total_seconds": time.monotonic() - start,
        "generations_completed": generation,
        "unique_candidates": fitter.calls,
        "forward_calls": fitter.integrations,
        "selected": selected,
        "top10_validation": hof,
        "history": history,
        "test_access": False,
        "paper_doi": "10.1016/j.jcp.2024.113261",
        "validation": "Top ten candidates by training BIC, ranked on validation trajectories",
    }
    (out / "result.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    fitter.log.close()
    print(
        json.dumps(
            {"status": result["status"], "case": args.case, "seed": args.seed, "equations": equations}
        ),
        flush=True,
    )
