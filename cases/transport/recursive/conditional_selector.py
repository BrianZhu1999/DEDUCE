"""Training-only conditional-gain search with exact expression diversity.

All columns come from the recursive algebraic-differential grammar.
Validation chooses only after training search and backward deletion finish.
"""
from dataclasses import dataclass
from contextlib import contextmanager
import itertools
import json
import signal
import threading
import time

import numpy as np
import sympy as sp
import torch

CAPS = (2, 3, 4, 5, 6, 8, 10, 12, 16, 24, 32, 48, 64)
BEAM_WIDTH = 64
PER_BUDGET = 4
TOP_GLOBAL = 128
TOP_PER_SIZE = 32
PENALTY = 1e-8
PRUNE = 1e-5
SCAN = 8192
MAX_DESIGN_CONDITION = 1e6


class SelectionBudgetExpired(TimeoutError):
    pass


@contextmanager
def training_deadline(deadline):
    """Interrupt expensive symbolic work while retaining completed fits."""
    if deadline is None or not hasattr(signal, 'setitimer') or threading.current_thread() is not threading.main_thread():
        yield
        return
    remaining = deadline - time.perf_counter()
    if remaining <= 0:
        raise SelectionBudgetExpired('Training selection budget exhausted')
    previous_handler = signal.getsignal(signal.SIGALRM)
    previous_timer = signal.getitimer(signal.ITIMER_REAL)
    started = time.perf_counter()
    previous_due = started + previous_timer[0] if previous_timer[0] else None
    previous_fired = False

    def arm():
        now = time.perf_counter()
        next_due = min(deadline, previous_due) if previous_due is not None else deadline
        signal.setitimer(signal.ITIMER_REAL, max(1e-6, next_due-now))

    def expired(signum, frame):
        nonlocal previous_due, previous_fired
        now = time.perf_counter()
        if previous_due is not None and previous_due <= now and previous_due < deadline:
            previous_fired = True
            previous_due = (previous_due + previous_timer[1]
                            if previous_timer[1] else None)
            if callable(previous_handler):
                previous_handler(signum, frame)
            elif previous_handler == signal.SIG_DFL:
                signal.signal(signal.SIGALRM, previous_handler)
                signal.raise_signal(signal.SIGALRM)
            arm()
            return
        raise SelectionBudgetExpired('Training selection budget exhausted')

    signal.signal(signal.SIGALRM, expired)
    arm()
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_handler)
        if previous_timer[0] and (not previous_fired or previous_timer[1]):
            signal.setitimer(signal.ITIMER_REAL,
                            max(1e-6, previous_due-time.perf_counter()), previous_timer[1])


def stable_lstsq(matrix, target, rcond=1e-10, method="svd"):
    """Least-squares solve with an explicit QR or SVD factorization."""
    if method == "qr":
        q, r = np.linalg.qr(matrix, mode='reduced')
        singular_values = np.linalg.svd(r, compute_uv=False)
        cutoff = rcond * (singular_values[0] if singular_values.size else 0.0)
        rank = int(np.count_nonzero(singular_values > cutoff))
        if rank == matrix.shape[1]:
            coef = np.linalg.solve(r, q.T @ target)
        else:
            coef = np.linalg.pinv(matrix, rcond=rcond) @ target
    elif method == "svd":
        u, singular_values, vh = np.linalg.svd(matrix, full_matrices=False)
        cutoff = rcond * (singular_values[0] if singular_values.size else 0.0)
        keep = singular_values > cutoff
        rank = int(np.count_nonzero(keep))
        coef = vh[keep].T @ ((u[:, keep].T @ target) / singular_values[keep])
    else:
        raise ValueError(f"unknown fit method: {method}")
    return coef, rank, singular_values


def robust_lstsq(matrix, target, rcond=1e-10, method="qr", huber_delta=1.5,
                 iterations=6):
    """Huber iteratively reweighted least squares on training rows only."""
    coef, rank, singular_values = stable_lstsq(matrix, target, rcond=rcond, method=method)
    for _ in range(max(1, int(iterations))):
        residual = target - matrix @ coef
        scale = 1.4826 * np.median(np.abs(residual - np.median(residual)))
        scale = max(float(scale), 1e-12)
        z = np.abs(residual) / (float(huber_delta) * scale)
        weights = np.minimum(1.0, 1.0 / np.maximum(z, 1.0))
        root = np.sqrt(weights)
        coef, rank, singular_values = stable_lstsq(matrix * root[:, None], target * root,
                                                    rcond=rcond, method=method)
    return coef, rank, singular_values


@dataclass
class State:
    support: tuple
    coef: np.ndarray
    mse: float
    complexity: int
    admissible: bool = True
    fit_rank: int = 0
    fit_singular_values: tuple = ()
    fit_solver_audit: dict | None = None
    # Training-only ranking of an extendable, inadmissible support. This never
    # changes its constrained coefficients, residual, or catalogue admission.
    exploration_mse: float | None = None


class Algebra:
    """Only exact algebraic identities remove duplicate scalar columns."""
    def __init__(self, exprs):
        self.exprs = exprs
        self.x = sp.Symbol('x')
        self.u = sp.Function('u')(self.x)
        self.jets = sp.symbols('u q1 q2 q3 q4 q5 q6 q7 q8 q9')
        self.trees = {}
        self.keys = {}

    def symbolic(self, e):
        key = e.text()
        if key in self.trees:
            return self.trees[key]
        if e.op == '1': v = sp.Integer(1)
        elif e.op.startswith('Param:'): v = sp.Symbol(e.op, real=True)
        elif e.op == 'u': v = self.u
        else:
            a = [self.symbolic(c) for c in e.args]
            if e.op == 'Add': v = a[0] + a[1]
            elif e.op == 'Mul': v = a[0] * a[1]
            elif e.op == 'Div': v = a[0] / a[1]
            elif e.op == 'Sin': v = sp.sin(a[0])
            elif e.op == 'Cos': v = sp.cos(a[0])
            elif e.op == 'Tanh': v = sp.tanh(a[0])
            elif e.op == 'Exp': v = sp.exp(a[0])
            elif e.op.startswith('D'): v = sp.diff(a[0], self.x, len(e.op)-1)
            else: raise ValueError(e.op)
        self.trees[key] = v
        return v

    def key(self, index):
        if index not in self.keys:
            raw = self.symbolic(self.exprs[index])
            sub = {sp.diff(self.u, self.x, k): self.jets[k] for k in range(1, 10)}
            sub[self.u] = self.jets[0]
            value = sp.expand(raw.xreplace(sub))
            # Coefficients are fitted independently; overall nonzero constants
            # do not create distinct columns. No data-similarity collapse.
            independent, dependent = value.as_independent(*self.jets, as_Add=False)
            if independent.is_zero:
                key = 'ZERO'
            else:
                terms = sp.Add.make_args(dependent)
                first = terms[0].as_independent(*self.jets, as_Add=False)[0]
                key = sp.srepr(sp.expand(dependent / first)) if first != 0 else sp.srepr(dependent)
            self.keys[index] = key
        return self.keys[index]


def select_equations(table, target, exprs, ntrain_rows, device, max_terms=8, deadline=None,
                     support_is_independent=None, max_condition=None,
                     fit_method="svd",final_admissible=None,complexity_bounds=None,
                     swap_rounds=2, swap_beam=16, robust_fit=False,
                     huber_delta=1.5, irls_iterations=6, coefficient_constraints=None, rank_partial=False):
    if coefficient_constraints is not None and robust_fit:
        raise ValueError('Constrained coefficient fitting requires ordinary least squares')
    started = time.perf_counter()
    raw = table.cpu().double().numpy()
    yy = target.cpu().double().numpy()
    scales = np.sqrt(np.einsum('ij,ij->j',raw[:ntrain_rows],raw[:ntrain_rows])/ntrain_rows)
    valid = np.isfinite(scales) & (scales > 1e-12)
    scales[~valid] = 1
    z = raw / scales
    z[:, ~valid] = 0
    train = z[:ntrain_rows]
    sizes = np.array([e.size for e in exprs], dtype=np.int32)
    algebra = Algebra(exprs)
    # Close columns require double precision before ranking, not merely after
    # screening. Tiny projected norms are recomputed by explicit subtraction.
    gpu = torch.as_tensor(train, dtype=torch.float64, device=device)
    norms = torch.linalg.vector_norm(gpu,dim=0).square()
    gpu_sizes = torch.as_tensor(sizes, device=device)
    selected, paths = [], []
    for eq in range(yy.shape[1]):
        check_admissible=final_admissible[eq] if isinstance(final_admissible,(list,tuple)) else final_admissible
        check_support=(support_is_independent[eq] if isinstance(support_is_independent,(list,tuple))
                       else support_is_independent)
        constraints_for=(coefficient_constraints[eq] if isinstance(coefficient_constraints,(list,tuple))
                         else coefficient_constraints)
        # State components share the family budget instead of allowing the
        # first component to consume the remaining components' search time.
        now = time.perf_counter()
        eq_deadline = (now + max(0., deadline-now)/(yy.shape[1]-eq)
                       if deadline is not None else None)
        training_cutoff = (now + .9*max(0., eq_deadline-now)
                           if eq_deadline is not None else None)
        y = yy[:ntrain_rows, eq]
        yrms = max(float(np.sqrt(np.mean(y*y))), 1e-12)
        cache = {}
        catalogue = {}

        def fit(indices):
            support = tuple(sorted(set(indices)))
            if len(support) > max_terms:
                raise ValueError('Search support exceeds the configured term budget')
            if support in cache: return cache[support]
            if not support:
                state = State((), np.empty(0), 1., 0)
            else:
                if complexity_bounds is not None and complexity_bounds[eq] is not None and int(sizes[list(support)].sum())>=complexity_bounds[eq]:
                    cache[support]=None
                    return None
                if check_support is not None and not check_support(support):
                    cache[support] = None
                    return None
                matrix = train[:, support]
                constraint_feasible = True
                solver_audit = {}
                if constraints_for is not None:
                    from .contract_runtime import fit_compiled_contract
                    constraint = constraints_for(support)
                    constraint_feasible = constraint['feasible']
                if constraints_for is not None and constraint_feasible:
                    coef, rank, singular_values, solver_audit = fit_compiled_contract(
                        matrix, y, constraint, scales=scales[list(support)],return_solver_audit=True)
                elif robust_fit:
                    coef, rank, singular_values = robust_lstsq(
                        matrix, y, rcond=1e-10, method=fit_method,
                        huber_delta=huber_delta, iterations=irls_iterations)
                else:
                    coef, rank, singular_values = stable_lstsq(
                        matrix, y, rcond=1e-10, method=fit_method)
                numerical_condition = solver_audit.get('numerical_identifiability_condition',
                    (float(singular_values[0]/singular_values[-1]) if len(singular_values) and singular_values[-1]>0 else None))
                if rank != len(support) or (max_condition is not None and numerical_condition is not None and
                       numerical_condition > max_condition):
                    cache[support] = None
                    return None
                residual = y - matrix @ coef
                state = State(support, coef, float(np.mean(residual**2)/yrms**2), int(sizes[list(support)].sum()))
                state.fit_rank = int(rank)
                state.fit_singular_values = tuple(map(float,singular_values))
                state.fit_solver_audit = solver_audit
                if check_admissible is not None:
                    state.admissible=constraint_feasible and bool(check_admissible(support,coef/scales[list(support)]))
                elif not constraint_feasible:
                    state.admissible=False
                if rank_partial and constraints_for is not None and not state.admissible and len(support) < max_terms:
                    # A physically incomplete support may be forced to zero.
                    # Rank its capacity to explain training data before it is
                    # completed, while retaining its actual constrained fit.
                    exploratory_coef, _, _ = stable_lstsq(
                        matrix, y, rcond=1e-10, method=fit_method)
                    exploratory_residual = y - matrix @ exploratory_coef
                    state.exploration_mse = float(
                        np.mean(exploratory_residual**2)/yrms**2)
            cache[support] = state
            # An incomplete support may gain a required physical contribution
            # after expansion, but only admissible equations enter the catalogue.
            if support and state.admissible: catalogue[support] = state
            return state

        def signature(state):
            return tuple(sorted(algebra.key(i) for i in state.support))

        def exploration_loss(state):
            return (state.exploration_mse if not state.admissible
                    and state.exploration_mse is not None else state.mse)

        def retain_pool(states, exploratory=False):
            loss = exploration_loss if exploratory else lambda state: state.mse
            states = sorted({s.support: s for s in states if s is not None}.values(),
                            key=lambda s: (s.complexity, loss(s), s.support))
            distinct = {}
            for state in states:
                key = signature(state)
                if key not in distinct: distinct[key] = state
            pool = list(distinct.values())
            keep = {}
            for cap in CAPS:
                eligible = sorted((s for s in pool if s.complexity <= cap), key=lambda s: (loss(s), s.complexity))
                for state in eligible[:PER_BUDGET]: keep[state.support] = state
            for state in sorted(pool, key=lambda s: (loss(s)+1e-9*s.complexity, s.complexity)):
                if len(keep) >= BEAM_WIDTH: break
                keep.setdefault(state.support, state)
            values = list(keep.values())
            if exploratory:
                # Cap insertion order must not remove the best partial fit
                # merely because shorter incomplete states filled earlier caps.
                values.sort(key=lambda s: (loss(s), s.complexity, s.support))
            return values[:BEAM_WIDTH]

        def retain(states):
            states=list(states)
            if check_admissible is None:
                return retain_pool(states)
            complete=retain_pool(s for s in states if s is not None and s.admissible)
            partial=retain_pool((s for s in states if s is not None and not s.admissible
                                and len(s.support)<max_terms), exploratory=rank_partial and constraints_for is not None)
            # Complete and extendable supports have separate slots, so an
            # inadmissible low residual cannot erase valid complete equations.
            ordered=[]
            for index in range(max(len(complete),len(partial))):
                for pool in (complete,partial):
                    if index<len(pool):ordered.append(pool[index])
                    if len(ordered)==BEAM_WIDTH:return ordered
            return ordered

        def additions(beam, include_elementary=False):
            """Rank additions using training rows only, for forward or swap steps."""
            # Only active models need observation-length residual arrays.
            # Storing one per fitted support grows as fits * observations.
            residuals = torch.as_tensor(np.column_stack([y-train[:,s.support]@s.coef if s.support else y for s in beam]), dtype=torch.float64, device=device)
            qparts = []
            offsets = [0]
            for state in beam:
                q = np.linalg.qr(train[:, state.support], mode='reduced')[0] if state.support else np.empty((len(y), 0))
                qparts.append(q)
                offsets.append(offsets[-1] + q.shape[1])
            qgpu = torch.as_tensor(np.concatenate(qparts, axis=1), dtype=torch.float64, device=device)
            # Accumulate per-state score vectors to make conditional ranking
            # over ALL columns, before any correlation shortlist is applied.
            scores = torch.empty((gpu.shape[1], len(beam)), dtype=torch.float64, device=device)
            for begin in range(0, gpu.shape[1], SCAN):
                if eq_deadline is not None and time.perf_counter() >= eq_deadline:
                    raise SelectionBudgetExpired('Training selection budget exhausted')
                end = min(begin+SCAN, gpu.shape[1])
                block = gpu[:, begin:end]
                dots = block.T @ residuals
                proj = qgpu.T @ block
                for j, state in enumerate(beam):
                    den = norms[begin:end] - proj[offsets[j]:offsets[j+1]].square().sum(0)
                    close = den <= len(y)*1e-6
                    if state.support and close.any():
                        qj = qgpu[:,offsets[j]:offsets[j+1]]
                        orthogonal_remainder = block[:,close] - qj @ proj[offsets[j]:offsets[j+1],close]
                        den[close] = orthogonal_remainder.square().sum(0)
                    score = dots[:,j].square() / den.clamp_min(1e-20)
                    score[den <= len(y)*1e-20] = -torch.inf
                    scores[begin:end,j] = score
            candidates = []
            for j, state in enumerate(beam):
                if eq_deadline is not None and time.perf_counter() >= eq_deadline:
                    raise SelectionBudgetExpired('Training selection budget exhausted')
                shortlist = set(torch.topk(scores[:,j], min(TOP_GLOBAL,len(exprs))).indices.cpu().tolist())
                for low, high in zip((0,*CAPS[:-1]), CAPS):
                    inds = torch.nonzero((gpu_sizes > low)&(gpu_sizes <= high), as_tuple=True)[0]
                    if len(inds):
                        order = torch.topk(scores[inds,j], min(TOP_PER_SIZE,len(inds))).indices
                        shortlist.update(inds[order].cpu().tolist())
                if include_elementary: shortlist.update(elementary.values())
                # Correct shortlist scores in double precision, then collapse
                # only exact symbolic duplicates; retain simple representatives.
                support_keys = {algebra.key(i) for i in state.support}
                options = {}
                for index in sorted(shortlist, key=lambda i:(sizes[i],i)):
                    if eq_deadline is not None and time.perf_counter() >= eq_deadline:
                        raise SelectionBudgetExpired('Training selection budget exhausted')
                    key = algebra.key(index)
                    if key in support_keys or key == 'ZERO': continue
                    if key in options: continue
                    options[key] = index
                    # Persist this completed training fit before the next
                    # symbolic identity can consume the remaining deadline.
                    candidate = fit((*state.support,index))
                    if candidate is not None: candidates.append(candidate)
            return candidates

        budget_interrupted = False
        try:
            with training_deadline(training_cutoff):
                beam = [fit(())]
                # Every elementary unary expression starts a branch. A mechanism whose
                # individual correlation is small can still be essential jointly.
                elementary = {}
                for i in np.flatnonzero(sizes <= 2):
                    elementary.setdefault(algebra.key(int(i)), int(i))
                for step in range(1, max_terms+1):
                    if eq_deadline is not None and time.perf_counter() > eq_deadline:
                        print(json.dumps({'search_stopped':'budget_reserve_for_validation','step':step}),flush=True)
                        break
                    candidates = additions(beam, include_elementary=step == 1)
                    if not candidates: break
                    beam = retain(candidates)
                    if step == 1:
                        for index in elementary.values():
                            state = fit((index,))
                            if (state is not None and (state.admissible or len(state.support)<max_terms)
                                    and state.support not in {s.support for s in beam}): beam.append(state)
                    if not beam:break
                    print(json.dumps({'selector':'conditional_diverse_beam','step':step,'beam':len(beam),
                                      'fits':len(cache),'best_training_mse':min(s.mse for s in beam),
                                      'seconds':time.perf_counter()-started}),flush=True)
                    if any(s.admissible and s.mse<1e-10 for s in beam):
                        print(json.dumps({'search_stopped':'training_numerical_tolerance','step':step}),flush=True)
                        break
                # The term cap limits model size, not the number of opportunities to
                # correct an earlier choice. Delete before adding: even intermediate
                # fits respect max_terms. Reference equations and validation rows play
                # no role in proposing these exchanges.
                for round_index in range(swap_rounds):
                    if not beam or any(s.admissible and s.mse<1e-10 for s in beam):
                        break
                    if eq_deadline is not None and time.perf_counter() > eq_deadline:
                        break
                    parents = sorted(beam, key=lambda s:(exploration_loss(s), s.complexity, s.support))[:swap_beam]
                    deletions = {}
                    for state in parents:
                        for dropped in state.support:
                            child = fit(i for i in state.support if i != dropped)
                            if child is not None:
                                deletions[child.support] = child
                    starts = list(deletions.values())
                    exchanged = []
                    before = min(s.mse for s in beam)
                    for begin in range(0, len(starts), BEAM_WIDTH):
                        if eq_deadline is not None and time.perf_counter() > eq_deadline:
                            break
                        exchanged.extend(additions(starts[begin:begin+BEAM_WIDTH]))
                    beam = retain([*beam, *exchanged])
                    after = min(s.mse for s in beam)
                    print(json.dumps({'selector':'training_term_exchange','round':round_index+1,
                        'parents':len(parents),'deletion_starts':len(starts),'fits':len(cache),
                        'best_training_mse':after,'previous_training_mse':before,
                        'max_intermediate_terms':max((len(s) for s in cache),default=0),
                        'seconds':time.perf_counter()-started}),flush=True)
                    if after >= before*(1-1e-10):
                        break
                # Examine every deletion subset of promising supports. Previously a
                # mistaken early inclusion was irreversible unless its coefficient tiny.
                finalists = retain(list(catalogue.values()))
                for state in finalists:
                    if eq_deadline is not None and time.perf_counter() > eq_deadline: break
                    # At high term caps, test one/two deletions then iterate sparse
                    # coefficient pruning; exhaustive 2**K subsets would be unbounded.
                    counts=range(1,len(state.support)) if len(state.support)<=10 else (len(state.support)-1,len(state.support)-2)
                    for count in counts:
                        for subset in itertools.combinations(state.support,count): fit(subset)
        except SelectionBudgetExpired:
            budget_interrupted = True
            print(json.dumps({'search_stopped':'training_deadline','equation':eq,
                              'completed_fits':len(catalogue)}),flush=True)
        entries = []
        vy = yy[ntrain_rows:,eq]
        variance = max(float(np.mean(vy*vy)),1e-24)
        cleaned = {}
        try:
            with training_deadline(eq_deadline):
                # Validate each completed training fit before moving on. This
                # leaves a usable result even if the validation reserve expires.
                for state in sorted(catalogue.values(), key=lambda s:(s.mse, s.complexity, s.support)):
                    current = state
                    for _ in range(max_terms):
                        support = tuple(i for i,c in zip(current.support,current.coef) if abs(c)>=PRUNE*yrms)
                        if support == current.support: break
                        reduced = fit(support)
                        if reduced is None or not reduced.admissible: break
                        current = reduced
                    if current is None or not current.support or current.support in cleaned:
                        continue
                    cleaned[current.support] = current
                    pred = z[ntrain_rows:,current.support] @ current.coef
                    if not np.isfinite(pred).all(): continue
                    vmse = float(np.mean((pred-vy)**2)/variance)
                    entries.append({'score':vmse+PENALTY*current.complexity,'validation_relative_mse':vmse,
                                    'training_relative_mse':current.mse,'complexity':current.complexity,
                                    'terms':[{'coefficient':float(c/scales[i]),'expression':exprs[i].pack(),'text':exprs[i].text()}
                                             for i,c in zip(current.support,current.coef)],
                                    'selector':'conditional_diverse_beam','validation_complexity_penalty':PENALTY,
                                    'admissibility_checked':check_admissible is not None,
                                    'physics_fit_diagnostics': {'fit_rank':current.fit_rank,
                                        'free_fit_singular_values':list(current.fit_singular_values),
                                        'free_fit_condition':(current.fit_singular_values[0]/current.fit_singular_values[-1]
                                            if current.fit_singular_values and current.fit_singular_values[-1]>0 else None),
                                        'coefficient_column_scales':scales[list(current.support)].tolist(),
                                        'fit_coordinates':'training_rms_normalized_columns',
                                        'solver_audit':current.fit_solver_audit}})
        except SelectionBudgetExpired:
            budget_interrupted = True
            print(json.dumps({'search_stopped':'validation_deadline','equation':eq,
                              'validated_fits':len(entries)}),flush=True)
        if not entries:
            if budget_interrupted:
                selected.append([]);paths.append([]);continue
            if complexity_bounds is not None and complexity_bounds[eq] is not None:
                selected.append([]);paths.append([]);continue
            raise RuntimeError('No finite validation candidate')
        entries.sort(key=lambda e:(e['score'],e['complexity']))
        entries[0]['selected'] = True
        selected.append(entries[0]['terms'])
        paths.append(entries)
        print(json.dumps({'equation':eq,'selected':entries[0],'fits':len(cache),'symbolic_keys':len(algebra.keys)},ensure_ascii=False),flush=True)
    return selected, paths
