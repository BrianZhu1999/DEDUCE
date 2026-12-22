"""Uniform clean-field search. Ground-truth equations are never imported."""
import argparse
import gc
import hashlib
import itertools
import json
import os
from pathlib import Path
import time
import numpy as np
import torch
import sympy as sp
from .expressions import Expr, Grammar, Algebra, unpack, make, is_diff
from .candidate_retention import polynomial_profile, retain_candidate_families
from .fields import load_blocks, Evaluator
from .evaluation_factory import create_evaluator, algebra_class, create_spatial_guard
from .conservation import audit_terms, is_flux_expression
from .scheduler import Scheduler
from .pareto import knee
from . import conditional_selector as selector

def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def out_json(path,value):Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,default=lambda x:x.item()),encoding='utf-8')


def metadata_snapshot(meta):
    """Persist public mask provenance without serializing observation arrays."""
    snapshot=dict(meta)
    quality=snapshot.pop('quality_mask',None)
    if quality is not None:
        mask=np.ascontiguousarray(quality,dtype=np.uint8)
        payload=hashlib.sha256()
        payload.update(str(mask.shape).encode());payload.update(mask.tobytes())
        snapshot['quality_mask_sha256']=payload.hexdigest()
        snapshot['quality_mask_shape']=list(mask.shape)
        snapshot['quality_mask_reliable_fraction']=float(mask.mean())
    return snapshot


def bounded_compute_batch(batch,device,seconds,budgeted):
    """Bound Python-heavy CPU work and short calls between deadline checks."""
    if not str(device).startswith('cuda') or (budgeted and seconds<30):
        return max(1,min(int(batch),256))
    return max(1,int(batch))

def targets(meta,evaluators):
    cols=[]
    for target in meta['targets']:
        expr=unpack(target['expression']) if 'expression' in target else Expr(target['field'])
        if 'multiplier' in target:expr=Expr('Mul',(Expr(target['multiplier']),expr))
        cols.append(torch.cat([e.block.project(e.field(expr),time_order=target['time_order']) for e in evaluators]))
    return torch.cat(cols,1)


def operation_cost(expression):
    return (len(expression.op)-1 if is_diff(expression.op) else 1)+sum(
        operation_cost(child) for child in expression.args)


def retain_search_candidates(chosen, front, entries, maximum=8, *, audit=None):
    """Bound final search output with the shared equation-family policy."""
    ordered=sorted(entries,key=lambda row:(row['score'],row['complexity']))
    simple=sorted(front,key=lambda row:(row['complexity'],row['validation_relative_mse']))[:1]
    return retain_candidate_families([*front,*ordered],maximum,
        required=[chosen,*simple],audit=audit)


def polynomial_family_order(expressions,indices,scores=None):
    """Round-robin differential/nonlinearity families at fixed total capacity."""
    cache,groups={},{}
    for index in indices:
        profile=polynomial_profile(expressions[index],cache)
        if profile is not None:groups.setdefault(profile,[]).append(index)
    def priority(index):
        expression=expressions[index]
        return operation_cost(expression),-(scores[index] if scores is not None else 0.),expression.text()
    queues=[sorted(group,key=priority) for group in groups.values()]
    queues.sort(key=lambda queue:priority(queue[0]))
    for depth in range(max((len(queue) for queue in queues),default=0)):
        for queue in queues:
            if depth<len(queue):yield queue[depth]


def rank_prefix(exprs,table,target,ntrain,cap):
    if cap<=0:return []
    if len(exprs)<=cap:return list(range(len(exprs)))
    z=table[:ntrain];y=target[:ntrain]
    scale=np.sqrt(np.einsum('ij,ij->j',z,z));dots=z.T@y
    score=np.max(np.abs(dots)/(np.maximum(scale[:,None],1e-30)*np.maximum(np.linalg.norm(y,axis=0),1e-30)),axis=1)
    # A flux can be weakly correlated with a time derivative while its outer
    # spatial derivative is strongly correlated. Retain that measured context.
    positions={e:i for i,e in enumerate(exprs)}
    for i,e in enumerate(exprs):
        if is_diff(e.op) and e.args[0] in positions:
            parent=positions[e.args[0]]
            score[parent]=max(score[parent],score[i])
    def balanced(indices,key,limit):
        if limit<=0:return []
        groups={}
        for i in indices:groups.setdefault(key(exprs[i]),[]).append(i)
        queues=[sorted(inds,key=lambda i:(exprs[i].size,-score[i],exprs[i].text()))
                for _,inds in sorted(groups.items())]
        selected=[]
        for depth in range(max((len(q) for q in queues),default=0)):
            for queue in queues:
                if depth<len(queue):selected.append(queue[depth])
                if len(selected)>=limit:return selected
        return selected
    # Small arithmetic trees can be useful only as an operand of a later
    # nonlinear flux. Their correlation with the time derivative need not be
    # large. Reserve a bounded share before selecting derivative-rich roots.
    # This rule uses syntax alone and is identical for every state field.
    def names(e):
        if not e.args:return () if e.op=='1' or e.op.startswith('Param:') else (e.op,)
        return tuple(sorted(set(name for child in e.args for name in names(child))))
    compact=[i for i,e in enumerate(exprs) if e.size<=5 and e.depth<=2
             and e.order==0 and e.time_order==0
             and not e.operators.intersection({'Sin','Cos','Tanh','Exp'})]
    reserve=max(1,cap//4)
    keep=set(balanced(compact,lambda e:(e.op,names(e)),reserve))
    tiny=[i for i,e in enumerate(exprs) if e.size<=2 or e.depth<=1]
    keep.update(balanced(tiny,lambda e:(e.op,names(e)),min(reserve,cap-len(keep))))
    # Derivatives of compact arithmetic fields may be necessary jointly while
    # having low marginal correlation. Keep bounded degree families before the
    # general root queue, so a larger candidate catalogue cannot erase them.
    differential=[i for i,e in enumerate(exprs) if e.order>0 and e.time_order==0]
    keep.update(itertools.islice(polynomial_family_order(exprs,differential,score),
                                min(max(1,cap//4),cap-len(keep))))
    by={}
    for i,e in enumerate(exprs):
        if i not in keep:by.setdefault((e.op,e.size),[]).append(i)
    # Round-robin quotas retain operator and size families. A final global
    # truncation by size would erase the algebraic reservation above.
    queues=[sorted(inds,key=lambda i:(-score[i],exprs[i].text()))
            for _,inds in sorted(by.items())]
    for depth in range(max((len(q) for q in queues),default=0)):
        if len(keep)>=cap:break
        for queue in queues:
            if depth<len(queue):keep.add(queue[depth])
            if len(keep)>=cap:break
    for i in np.argsort(-score):
        if len(keep)>=cap:break
        keep.add(int(i))
    return sorted(keep,key=lambda i:(exprs[i].size,exprs[i].text()))


def gradient_flux_closure(pool, grammar, seen):
    """Add generic powers of measured gradients inside an outer flux derivative."""
    fields = [e for e in pool if not e.args and e.op != "1" and not e.op.startswith("Param:")]
    if not fields:
        return
    for axis in grammar.axes:
        gradients = [make("D" + axis, field) for field in fields]
        for degree in (2, 3):
            for factors in itertools.combinations_with_replacement(gradients, degree):
                flux = factors[0]
                for factor in factors[1:]:
                    flux = make("Mul", flux, factor)
                candidate = make("D" + axis, flux)
                if not grammar.allowed(candidate) or candidate in seen:
                    continue
                seen.add(candidate)
                yield candidate


def differential_closure(expressions,grammar,seen):
    """Outer derivative look-ahead before correlation-based prefix pruning.

    Every field and operator is treated alike. Traversal uses mathematical
    operation count, including the order of a differential node, then text.
    Field sets define syntax groups with the same rule for every name. No
    reference equations, target units or fitted coefficients enter traversal.
    """
    operations=[op for op in grammar.operations() if is_diff(op)]
    ordered=sorted(expressions,key=lambda e:(operation_cost(e),e.text()))
    polynomial=(ordered[index] for index in polynomial_family_order(
        ordered,range(len(ordered))) if ordered[index].time_order==0)
    compact=iter(e for e in ordered if e.size<=8 and e.order<=1 and e.time_order==0
                 and not e.operators.intersection({'Sin','Cos','Tanh','Exp'}))
    general=iter(ordered)
    # Preserve polynomial differential families and compact rational parents
    # before traversing the general catalogue. All streams share the original
    # closure budget; each parent is visited once.
    def parents():
        visited=set()
        while True:
            emitted=False
            for stream in (polynomial,compact,general,general):
                for parent in stream:
                    if parent in visited:continue
                    visited.add(parent);yield parent;emitted=True;break
            if not emitted:return
    for e in parents():
        for op in operations:
            candidate=make(op,e)
            if not grammar.allowed(candidate):continue
            if candidate in seen:continue
            seen.add(candidate)
            yield candidate

def validation_groups(blocks):
    """Group every weak-row scale by its declared independent trajectory."""
    labels = {}
    groups = []
    for block in blocks:
        if block.split != 'validation':
            continue
        key = str(getattr(block, 'independent_group_id', 'undeclared'))
        label = labels.setdefault(key, len(labels))
        groups.append(np.full(block.rows, label, dtype=int))
    return np.concatenate(groups) if groups else np.empty(0, dtype=int)


def pareto_select(entries,table,target,exprs,ntrain,mode,groups=None,
                  physics_contract=None, target_field='u', target_time_order=1):
    # A candidate with a non-finite validation score cannot participate in
    # model selection.  Keeping it would make min() choose an undefined score
    # and could silently write an invalid result for noisy observations.
    entries=[row for row in entries if all(np.isfinite(float(row.get(key, np.nan)))
                                          for key in ('training_relative_mse','validation_relative_mse','score'))]
    if not entries:
        raise RuntimeError('No finite validation candidates available for model selection')
    if physics_contract:
        from .contract_runtime import split_search_contract, assess_search_contract
        modes = split_search_contract(physics_contract)
        if not modes['exact'] and not modes['approximate']:
            selected, front = pareto_select(entries, table, target, exprs, ntrain, mode, groups)
            for row in entries:
                row.update(assess_search_contract(row['terms'], physics_contract,
                    target_field=target_field, target_time_order=target_time_order))
            return selected, front
        # Physics-aware selection is opt-in through a declarative contract in
        # metadata or the search configuration.  It replaces the numerical
        # lambda with hard physical admissibility, a Pareto frontier and a
        # one-standard-error complexity choice.  The sealed test array is not
        # available to this function.
        from .physics import select_candidate
        from .contract_runtime import (split_search_contract, assess_search_contract,
                                           PhysicsContractCompiler, serializable_compilation)
        exact_rules = split_search_contract(physics_contract)['exact']
        if groups is not None:
            groups = np.asarray(groups)
            if groups.size == len(target):
                groups = groups[ntrain:]
            if groups.size != len(target) - ntrain:
                raise ValueError('Validation group labels do not match validation rows')
        if groups is not None:
            index = {e.text(): i for i, e in enumerate(exprs)}
            denominator = max(float(np.mean(target[ntrain:] ** 2)), 1e-30)
            for row in entries:
                prediction = sum(
                    float(term['coefficient']) * table[ntrain:, index[term['text']]]
                    for term in row['terms'])
                losses = (prediction - target[ntrain:]) ** 2 / denominator
                row['validation_group_losses'] = [
                    float(losses[groups == group].mean())
                    for group in np.unique(groups) if group >= 0 and np.any(groups == group)
                ]
        selected, audited, physics_audit = select_candidate(
            entries, exact_rules, target_field=target_field,
            target_time_order=target_time_order, one_standard_error=True)
        for source in entries:
            source.update(assess_search_contract(source['terms'], physics_contract,
                target_field=target_field, target_time_order=target_time_order))
            compiled = PhysicsContractCompiler().compile(physics_contract,
                expressions=[term['expression'] for term in source['terms']],
                target_field=target_field, target_time_order=target_time_order)
            source['physics_compiled_contract'] = serializable_compilation(compiled)
        for source, audited_row in zip(entries, audited):
            source.update({key: value for key, value in audited_row.items()
                           if key.startswith('physics_')})
            source.pop('_physics_index', None)
        front_indices = physics_audit.get('pareto_front_indices', [])
        front = [entries[index] for index in front_indices if index < len(entries)]
        if not front:
            front = [selected]
        for row in front:
            row.pop('selected', None)
        selected['selected'] = True
        selected['selection_tolerance'] = physics_audit.get('validation_standard_error') or 0.
        selected['selection_finalized'] = physics_audit.get('finalized', False)
        selected['validation_independent_groups'] = physics_audit.get('validation_group_count', 0)
        selected['physics_selection_audit'] = physics_audit
        return selected, front
    best={}
    for row in entries:
        c=row['complexity']
        if c not in best or row['validation_relative_mse']<best[c]['validation_relative_mse']:best[c]=row
    front=[];error=float('inf')
    for complexity in sorted(best):
        row=best[complexity]
        if row['validation_relative_mse']<error:front.append(row);error=row['validation_relative_mse']
    if mode=='minimum_residual':chosen=min(front,key=lambda r:r['validation_relative_mse'])
    elif mode=='penalized_validation':chosen=min(front,key=lambda r:(r['score'],r['complexity'],r['validation_relative_mse']))
    elif mode=='knee':
        chosen,diagnostic=knee(front)
        chosen['pareto_geometry']=diagnostic
    else:
        top=min(front,key=lambda r:r['validation_relative_mse'])
        index={e.text():i for i,e in enumerate(exprs)}
        pred=sum(term['coefficient']*table[ntrain:,index[term['text']]] for term in top['terms'])
        losses=(pred-target[ntrain:])**2/max(np.mean(target[ntrain:]**2),1e-30)
        block_losses=[float(losses[groups==g].mean()) for g in np.unique(groups) if g>=0] if groups is not None else []
        se=float(np.std(block_losses,ddof=1)/np.sqrt(len(block_losses))) if len(block_losses)>1 else 0
        threshold=top['validation_relative_mse']+max(se,1e-8)
        chosen=min((r for r in front if r['validation_relative_mse']<=threshold),key=lambda r:(r['complexity'],r['validation_relative_mse']))
        chosen['validation_independent_groups']=len(block_losses)
        chosen['selection_tolerance']=max(se,1e-8)
    for row in front:row.pop('selected',None)
    chosen['selected']=True
    return chosen,front

def has_spatial_derivative(expression):
    """Return whether an expression contains a spatial differential node.

    This is a generic PDE-type guard for static targets.  It does not inspect
    target names, reference supports, coefficients, or test values.
    """
    return is_diff(expression.op) or any(
        has_spatial_derivative(child) for child in expression.args
    )

def unpack_selected_terms(row):
    return [(unpack(term['expression']), float(term['coefficient'])) for term in row['terms']]


def static_guard_audit(guard):
    definition=getattr(guard,'definition',None)
    ambiguities=[report for report in getattr(definition,'support_cache',{}).values()
                 if report.get('detected')]
    return {'checked':getattr(guard,'checked',0),'rejected':getattr(guard,'rejected',0),
            'last_report':getattr(guard,'last_report',None),
            'last_support_report':getattr(guard,'last_support_report',None),
            'cached_definition_ambiguity_count':len(ambiguities),
            'definition_ambiguities':ambiguities[:8]}


def admissible_static_rows(entries,guard,deadline=None):
    """Check complete equations before any error or complexity compression."""
    retained=[]
    exhausted=False
    for row in entries:
        if not all(np.isfinite(float(row.get(key,np.nan))) for key in
                   ('training_relative_mse','validation_relative_mse','score')):
            continue
        if row.get('admissibility_checked'):
            retained.append(row)
            continue
        if exhausted or (deadline is not None and time.perf_counter()>=deadline):
            continue
        terms=unpack_selected_terms(row)
        expressions=[expression for expression,_ in terms]
        try:
            with selector.training_deadline(deadline):
                support_check=getattr(guard,'support_admissible',None)
                if support_check is not None and not support_check(expressions):continue
                if not guard(expressions,[coefficient for _,coefficient in terms]):continue
                row['admissibility_checked']=True
                retained.append(row)
        except selector.SelectionBudgetExpired:
            exhausted=True
    return retained


def singleton_checkpoints(table,target,expressions,ntrain,penalty,guard=None,deadline=None,
                          physics_guard=None,coefficient_constraints=None):
    """Fit all singleton supports; compress complexity only after admissibility."""
    sums=np.einsum('ij,ij->j',table[:ntrain],table[:ntrain])
    coefficients=np.divide(table[:ntrain].T@target[:ntrain],sums,
                           out=np.zeros_like(sums),where=sums>1e-24)
    fit_diagnostics = {}
    if coefficient_constraints is not None:
        from .contract_runtime import fit_compiled_contract
        for index in range(len(expressions)):
            if deadline is not None and time.perf_counter()>=deadline:
                coefficients[index:]=np.nan
                break
            constraint=coefficient_constraints((index,))
            if not constraint['feasible']:
                coefficients[index]=np.nan
                continue
            coef,rank,singular,solver_audit=fit_compiled_contract(table[:ntrain,index:index+1],target[:ntrain],constraint,return_solver_audit=True)
            fit_diagnostics[index] = {'fit_rank':int(rank), 'free_fit_singular_values':singular.tolist(),
                'free_fit_condition':float(singular[0]/singular[-1]) if len(singular) and singular[-1]>0 else None,
                'coefficient_column_scales':[1.], 'fit_coordinates':'raw_columns','solver_audit':solver_audit}
            coefficients[index]=coef[0] if rank==1 else np.nan
    train_scale=max(float(np.dot(target[:ntrain],target[:ntrain])),1e-30)
    valid_scale=max(float(np.dot(target[ntrain:],target[ntrain:])),1e-30)
    by_complexity={}
    for begin in range(0,len(expressions),256):
        if deadline is not None and begin and time.perf_counter()>=deadline:break
        ids=np.arange(begin,min(begin+256,len(expressions)))
        residual_train=table[:ntrain,ids]*coefficients[ids]-target[:ntrain,None]
        residual_valid=table[ntrain:,ids]*coefficients[ids]-target[ntrain:,None]
        train_losses=np.einsum('ij,ij->j',residual_train,residual_train)/train_scale
        valid_losses=np.einsum('ij,ij->j',residual_valid,residual_valid)/valid_scale
        rows=[]
        for j,index in enumerate(ids):
            if sums[index]<=1e-24 or not np.isfinite(train_losses[j]+valid_losses[j]):continue
            expression=expressions[index]
            if physics_guard is not None and not physics_guard((index,),coefficients[index:index+1]):
                continue
            rows.append({'score':float(valid_losses[j]+penalty*expression.size),
                'validation_relative_mse':float(valid_losses[j]),
                'training_relative_mse':float(train_losses[j]),'complexity':expression.size,
                'physics_fit_diagnostics':fit_diagnostics.get(index, {}),
                'terms':[{'coefficient':float(coefficients[index]),
                    'expression':expression.pack(),'text':expression.text()}],
                'selector':'singleton_budget_checkpoint','search_branch':'singleton',
                'validation_complexity_penalty':penalty})
        if guard is not None:rows=admissible_static_rows(rows,guard,deadline)
        for row in rows:
            size=row['complexity']
            if size not in by_complexity or row['score']<by_complexity[size]['score']:
                by_complexity[size]=row
    return [by_complexity[size] for size in sorted(by_complexity)]


def build_parser():
    p=argparse.ArgumentParser()
    p.add_argument('--root',default=str(Path(__file__).resolve().parent));p.add_argument('--case',required=True)
    p.add_argument('--seed',type=int,default=0);p.add_argument('--device',default='cuda:0')
    p.add_argument('--variant',default='full',choices=['full','clean_core','no_manifold','no_dimensions','no_pareto','round_robin','random'])
    p.add_argument('--layers',type=int,default=3);p.add_argument('--prefix-cap',type=int,default=512)
    p.add_argument('--budget',type=int,default=500000);p.add_argument('--chunk',type=int,default=64)
    p.add_argument('--decision-batch',type=int,default=64)
    p.add_argument('--compute-batch',type=int,default=0,help='Zero selects a device-memory-aware batch')
    p.add_argument('--compute-batch-cap',type=int,default=8192)
    p.add_argument('--workspace-gib',type=float,default=10.0)
    p.add_argument('--closure-budget',type=int,default=100000)
    p.add_argument('--max-terms',type=int,default=8);p.add_argument('--seconds',type=int,default=14400)
    p.add_argument('--kmax',type=int,default=4);p.add_argument('--beam',type=int,default=64)
    p.add_argument('--swap-rounds',type=int,default=2)
    p.add_argument('--swap-beam',type=int,default=16)
    p.add_argument('--weak-rows',type=int,default=0,help='Maximum weak rows per trajectory, zero keeps all')
    p.add_argument('--weak-rows-list',default='',help='Comma-separated short/medium/long weak-row counts combined in one search')
    p.add_argument('--weak-width-list',default='',help='Comma-separated spatial test-function support widths paired with weak-row scales')
    p.add_argument('--weak-row-seed',type=int,default=0,help='Seed for dimension-only weak-row resampling')
    p.add_argument('--feature-cap',type=int,default=200000)
    p.add_argument('--save-full-features',action='store_true')
    p.add_argument('--budgeted-selection',action='store_true',
                   help='Use remaining wall time for selection and save branch checkpoints')
    p.add_argument('--run-id',default='scalar')
    p.add_argument('--pareto-rule',choices=['knee','independent_standard_error','penalized_validation'],default='penalized_validation')
    p.add_argument('--complexity-penalty',type=float,default=1e-8)
    p.add_argument('--physics-contract',default=None,
                   help='Mode-aware physical declarations with verified independent covariance for approximate rules')
    p.add_argument('--fit-method',choices=['svd','qr'],default='svd',
                   help='Stable coefficient factorization used during model selection')
    p.add_argument('--operator-prior', choices=['open','polynomial_differential','flux_conservation'], default='open',
                   help='Generic grammar. flux_conservation keeps open algebra inside an outer spatial derivative.')
    p.add_argument('--conservation-axis', choices=['x','y','z'], default=None,
                   help='Optional outer-flux direction filter; unset preserves multi-direction flux behavior')
    p.add_argument('--conservation-audit', action='store_true',
                   help='Record symbolic Euler-operator conservation audits for selected equations')
    p.add_argument('--robust-fit',action='store_true',
                   help='Use Huber iteratively reweighted fitting on training rows')
    p.add_argument('--huber-delta',type=float,default=1.5)
    p.add_argument('--irls-iterations',type=int,default=6)
    p.add_argument('--fast-final-selection',action='store_true',
                   help='Select from completed branch paths without repeated symbolic guard scans')
    p.add_argument('--require-spatial-term',action='store_true',
                   help='For static targets, retain only models containing at least one spatial derivative')
    p.add_argument('--enforce-target-units',action='store_true',
                   help='Keep candidate columns whose physical units match at least one target_units entry')
    p.add_argument('--final-reserve',type=float,default=30.0,
                   help='Seconds reserved for final validation and result writing')
    return p


@torch.no_grad()
@torch.no_grad()
def execute_search(a, loaded=None):
    """Run the same search for CLI files or preconstructed observation blocks.

    ``loaded`` is (metadata, blocks, preprocessing_audit). The caller may pass
    in-memory blocks; enumeration checkpoints still use the requested root.
    Reference fields and reference equations are never part of this interface.
    """
    root=Path(a.root);out=root
    out.mkdir(parents=True,exist_ok=True)
    if (out/'result.json').exists():raise FileExistsError('Preserve completed result; choose new root/variant/seed')
    started=time.perf_counter();torch.set_num_threads(1)
    code_root=Path(__file__).resolve().parent
    source_hashes={str(p.relative_to(code_root)):digest(p) for p in sorted(code_root.glob('*.py'))}
    torch.manual_seed(a.seed);np.random.seed(a.seed)
    torch.empty((),device=a.device)
    if str(a.device).startswith('cuda'):torch.cuda.reset_peak_memory_stats(a.device)
    use_manifold=a.variant not in ('no_manifold','clean_core')
    use_dimensions=a.variant not in ('no_dimensions','clean_core')
    weak_rows_list=[int(x) for x in a.weak_rows_list.split(',') if x.strip()]
    weak_width_list=[int(x) for x in a.weak_width_list.split(',') if x.strip()]
    if loaded is None:
        meta,blocks,manifold=load_blocks(root/'data'/a.case,a.device,use_manifold,kmax=a.kmax,weak_rows=a.weak_rows,
                                         weak_rows_list=weak_rows_list or None,weak_row_seed=a.weak_row_seed,
                                         weak_width_list=weak_width_list or None)
        metadata_hash=digest(root/'data'/a.case/'metadata.json')
    else:
        meta,blocks,manifold=loaded
        metadata_hash=hashlib.sha256(json.dumps(metadata_snapshot(meta),sort_keys=True).encode()).hexdigest()
    out_json(out/'metadata_snapshot.json',metadata_snapshot(meta))
    evals=[create_evaluator(b,meta) for b in blocks];ntrain=sum(b.rows for b in blocks if b.split=='train')
    y=targets(meta,evals);yn=y.cpu().numpy();val_groups=validation_groups(blocks)
    exclude={t['field'] for t in meta['targets'] if t['time_order']==0 and 'field' in t}
    physics_contract=getattr(a,'physics_contract',None) or meta.get('physics_contract')
    if isinstance(physics_contract,str):
        try:
            physics_contract=json.loads(physics_contract)
        except json.JSONDecodeError as error:
            raise ValueError('physics_contract must be a mapping or JSON object') from error
    if physics_contract is not None and not isinstance(physics_contract,(dict,list,str)):
        raise ValueError('physics_contract must be a mapping or a sequence of constraints')
    if physics_contract:
        from .contract_runtime import PhysicsContractCompiler, validate_calibration_groups
        physics_contract = PhysicsContractCompiler().prepare_for_search(physics_contract)
        validate_calibration_groups(physics_contract, blocks)
    static=all(t['time_order']==0 for t in meta['targets'])
    states={f['name'] for f in meta['fields'] if f.get('role')=='state' and f['name'] not in exclude}
    def depends_state(e):return e.op in states or any(depends_state(c) for c in e.args)
    units={f['name']:f['units'] for f in meta['fields'] if f['name'] not in exclude}
    max_order = 2 if a.operator_prior == 'polynomial_differential' else 4
    grammar=Grammar(units,meta['spatial_axes'],meta.get('coordinate_units'),use_dimensions,
                    max_order=meta.get('grammar_max_order',max_order),
                    max_nodes=meta.get('grammar_max_nodes',17),operator_prior=a.operator_prior,
                    max_time_order=1 if all(t['time_order']==2 for t in meta['targets']) else 0)
    pool=[Expr('1')]+[Expr(name) for name in units]+[Expr('Param:'+name) for name in meta.get('parameters',{})]
    fixed_candidates=meta.get('fixed_candidate_expressions')
    if fixed_candidates is not None:
        if not fixed_candidates:raise ValueError('Fixed candidate list is empty')
        pool=list(dict.fromkeys(unpack(item) for item in fixed_candidates))
        if any(e.time_order>grammar.max_time_order for e in pool):
            raise ValueError('Right-hand time derivative reaches target order')
        a.layers=1
    observed_values=sum(int(np.prod(b.shape)) for b in blocks)
    # The CPU stores a large shared DAG when full field values exceed VRAM.
    offload=observed_values*a.prefix_cap*8>8*1024**3
    memory_prefix_cap=(a.prefix_cap if a.variant=='clean_core' else
                       max(len(pool),min(a.prefix_cap,int(28*1024**3/max(observed_values*16,1)))))
    max_block_values=max(int(np.prod(b.shape)) for b in blocks)
    legacy_chunk=min(a.chunk,max(4,int(768*1024**2/max(max_block_values*8,1))))
    decision_batch=max(1,a.decision_batch)
    automatic_compute=max(decision_batch,min(a.compute_batch_cap,
        int(a.workspace_gib*1024**3/max(max_block_values*8*6,1))))
    compute_batch=max(1,a.compute_batch) if a.compute_batch else automatic_compute
    if a.variant!='clean_core':compute_batch=legacy_chunk
    compute_batch=bounded_compute_batch(compute_batch,a.device,a.seconds,a.budgeted_selection)
    mode=('round_robin' if a.variant=='clean_core' else
          (a.variant if a.variant in ('round_robin','random') else 'q_learning'))
    scheduler=Scheduler(a.seed,mode);seen=set();exprs=[];tables=[];stats=[];total=0
    ytrain,yval=y[:ntrain],y[ntrain:]
    ynorm=(ytrain.square().sum(0)).clamp_min(1e-30)
    best_gain=np.zeros(y.shape[1]);enumeration_started=time.perf_counter()
    enumeration_deadline=started+a.seconds*(.4 if a.seconds<30 else .65)
    for layer in range(1,a.layers+1):
        last_progress=time.perf_counter()
        for e in evals:
            for start in range(0,len(pool),compute_batch):
                e.batch(pool[start:start+compute_batch])
                if offload:e.offload()
        streams=({op:iter(grammar.stream(pool,op,seen)) for op in grammar.operations()}
                 if fixed_candidates is None else {})
        if layer==1:streams['terminal']=iter(pool)
        exhausted=set();stage_expr=[];raw=0
        # Prefix stages also have the same computational cap, independent of case.
        stage_budget=a.budget if layer==a.layers else min(a.budget,100000)
        closure_budget=(a.closure_budget if layer < a.layers else
                        (min(a.closure_budget, 8192) if fixed_candidates is None else 0))
        # Reserve part of the final layer for outer derivatives of new fluxes.
        operator_deadline=(enumeration_deadline-.2*max(0.,enumeration_deadline-time.perf_counter())
                           if layer==a.layers and closure_budget else enumeration_deadline)
        cache_dir=out/'enumeration_cache';cache_dir.mkdir(exist_ok=True)
        stage_store=np.lib.format.open_memmap(cache_dir/f'layer_{layer}.npy',mode='w+',dtype=np.float64,
            shape=(len(yn),stage_budget+closure_budget),fortran_order=True)
        out_json(cache_dir/f'prefix_{layer}.json',{'layer':layer,'expressions':[e.pack() for e in pool]})
        deterministic_batches=a.variant=='clean_core'
        while raw<stage_budget and len(exhausted)<len(streams):
            if time.perf_counter()>operator_deadline:break
            candidates=[];scheduled=[]
            while (len(candidates)<compute_batch and raw+len(candidates)<stage_budget and
                   len(exhausted)<len(streams)):
                families=[f for f in streams if f not in exhausted]
                family=scheduler.choose(families,layer,(raw+len(candidates))/stage_budget)
                take=(min(decision_batch,compute_batch-len(candidates),stage_budget-raw-len(candidates))
                      if deterministic_batches else min(legacy_chunk,stage_budget-raw))
                part=list(itertools.islice(streams[family],take))
                if not part:
                    exhausted.add(family)
                    if not deterministic_batches:break
                    continue
                candidates.extend(part);scheduled.append((family,len(part),families))
                if deterministic_batches:
                    scheduler.update(family,0.,len(part),families)
                else:break
            if not candidates:continue
            weak_plan=Evaluator.compile_weak_stream_plan(candidates)
            vals=torch.cat([e.weak_stream(candidates,weak_plan) for e in evals])
            good=torch.isfinite(vals).all(0)&(vals[:ntrain].abs().amax(0)<1e12)&(vals[:ntrain].square().sum(0)>1e-24)
            raw+=len(candidates);total+=len(candidates)
            indices=torch.where(good)[0]
            reward=0.
            if len(indices):
                kept=candidates if len(indices)==len(candidates) else [candidates[i] for i in indices.cpu().tolist()]
                valid=vals[:,indices]
                if not deterministic_batches:
                    coef=(valid[:ntrain].T@ytrain)/(valid[:ntrain].square().sum(0)[:,None].clamp_min(1e-30))
                    train_gain=(valid[:ntrain].T@ytrain).square()/(valid[:ntrain].square().sum(0)[:,None]*ynorm).clamp_min(1e-30)
                    best=torch.argmax(train_gain,dim=0)
                    preds=valid[ntrain:,best]*coef[best,torch.arange(y.shape[1],device=y.device)]
                    val_gain=1-((preds-yval).square().sum(0)/yval.square().sum(0).clamp_min(1e-30))
                    val_gain_cpu=val_gain.cpu().numpy()
                    improvement=np.maximum(val_gain_cpu-best_gain,0)
                    reward=float(improvement.mean());best_gain=np.maximum(best_gain,val_gain_cpu)
                begin=len(stage_expr);stage_store[:,begin:begin+len(kept)]=valid.cpu().numpy()
                stage_expr.extend(kept)
            if not deterministic_batches:
                family,_,families=scheduled[0]
                scheduler.update(family,reward,len(candidates),families)
            if time.perf_counter()-last_progress>30:
                print(json.dumps({'stage':'enumerate','layer':layer,'evaluated':raw,'retained':len(stage_expr),'seconds':time.perf_counter()-started}),flush=True)
                last_progress=time.perf_counter()
        closure_raw=0
        closure_stream=iter(itertools.chain(gradient_flux_closure(pool,grammar,seen),
                                             differential_closure(stage_expr,grammar,seen)))
        while closure_raw<closure_budget and time.perf_counter()<enumeration_deadline:
            candidates=list(itertools.islice(closure_stream,min(compute_batch,closure_budget-closure_raw)))
            if not candidates:break
            weak_plan=Evaluator.compile_weak_stream_plan(candidates)
            vals=torch.cat([e.weak_stream(candidates,weak_plan) for e in evals])
            good=torch.isfinite(vals).all(0)&(vals[:ntrain].abs().amax(0)<1e12)&(vals[:ntrain].square().sum(0)>1e-24)
            indices=torch.where(good)[0]
            if len(indices):
                kept=candidates if len(indices)==len(candidates) else [candidates[i] for i in indices.cpu().tolist()]
                begin=len(stage_expr)
                stage_store[:,begin:begin+len(kept)]=vals[:,indices].cpu().numpy()
                stage_expr.extend(kept)
            closure_raw+=len(candidates);total+=len(candidates)
            if time.perf_counter()-last_progress>30:
                print(json.dumps({'stage':'differential_closure','layer':layer,'evaluated':closure_raw,
                                  'retained':len(stage_expr),'seconds':time.perf_counter()-started}),flush=True)
                last_progress=time.perf_counter()
        if not stage_expr:raise RuntimeError('No finite nonzero features')
        stage_store.flush();table=stage_store[:,:len(stage_expr)]
        out_json(cache_dir/f'layer_{layer}.json',{'expressions':[e.pack() for e in stage_expr],'finite_columns':len(stage_expr)})
        exprs.extend(stage_expr);tables.append(table)
        stats.append({'layer':layer,'input_nodes':len(pool),'evaluated':raw+closure_raw,
                      'operator_stream_evaluated':raw,'differential_closure_evaluated':closure_raw,
                      'finite_columns':len(stage_expr),'stream_exhausted':len(exhausted)==len(streams),'grammar_counts':dict(grammar.counts)})
        print(json.dumps({'stage':'layer_done',**stats[-1]}),flush=True)
        if layer<a.layers:
            # Retain roots on training correlation, complexity and operator diversity.
            joint=pool+stage_expr
            old=torch.cat([e.weak(pool) for e in evals]).cpu().numpy()
            ptable=np.concatenate((old,table),1)
            ids=rank_prefix(joint,ptable,yn,ntrain,memory_prefix_cap)
            pool=list(dict.fromkeys(joint[i] for i in ids))
            for e in evals:e.retain(pool)
            del ptable,old
        if time.perf_counter()>enumeration_deadline:break
    rawtable=np.lib.format.open_memmap(cache_dir/'combined.npy',mode='w+',dtype=np.float64,
        shape=(len(yn),sum(t.shape[1] for t in tables)),fortran_order=True)
    offset=0
    for t in tables:
        rawtable[:,offset:offset+t.shape[1]]=t;offset+=t.shape[1]
    rawtable.flush();del tables,t,table,stage_store
    # First occurrence wins only for identical canonical AST, never by field similarity.
    unique={}
    for i,e in enumerate(exprs):unique.setdefault(e,i)
    ids=[i for e,i in unique.items() if not static or depends_state(e)]
    exprs=[exprs[i] for i in ids];rawtable=rawtable[:,ids]
    target_unit_filter=None
    if a.enforce_target_units:
        declared=meta.get('target_units')
        if not declared:
            raise ValueError('--enforce-target-units requires metadata.target_units')
        target_unit_filter={tuple(int(v) for v in unit) for unit in declared}
        keep=[i for i,e in enumerate(exprs) if grammar.dim(e) is not None and tuple(grammar.dim(e)) in target_unit_filter]
        if not keep:
            raise RuntimeError('No candidate columns match target_units')
        exprs=[exprs[i] for i in keep];rawtable=rawtable[:,keep]
    generated_finite_columns=len(exprs)
    if a.operator_prior == 'flux_conservation':
        keep=[i for i,e in enumerate(exprs) if is_flux_expression(e, a.conservation_axis)]
        if not keep:
            raise RuntimeError('No outer spatial-flux candidates retained')
        exprs=[exprs[i] for i in keep]
        rawtable=rawtable[:,keep]
    evaluated_columns=len(exprs)
    if len(exprs)>a.feature_cap:
        ids=rank_prefix(exprs,rawtable,yn,ntrain,a.feature_cap)
        exprs=[exprs[i] for i in ids];rawtable=rawtable[:,ids]
    enumeration_s=time.perf_counter()-enumeration_started
    np.save(cache_dir/'selection_table.npy',rawtable)
    np.save(cache_dir/'targets.npy',yn)
    np.save(cache_dir/'validation_groups.npy',val_groups)
    out_json(cache_dir/'selection_manifest.json',{'expressions':[e.pack() for e in exprs],
        'config':vars(a),'data_hash':meta['data_sha256'],'metadata_hash':metadata_hash,'source_hashes':source_hashes,
        'layers':stats,'ntrain':ntrain,'generated_evaluated':total,'finite_unique_columns':evaluated_columns,
        'enumeration_seconds':enumeration_s,'manifold':manifold})
    print(json.dumps({'stage':'selection','columns':len(exprs),'rows':len(rawtable),'ntrain':ntrain}),flush=True)
    shared_counts={'field_nodes_computed':sum(e.computed for e in evals),'field_cache_hits':sum(e.hits for e in evals),'weak_nodes_projected':sum(e.projected for e in evals),
                   'face_nodes_computed':sum(getattr(e,'face_nodes_computed',0) for e in evals),
                   'face_cache_hits':sum(getattr(e,'face_cache_hits',0) for e in evals)}
    quality_audits=[{'split':b.split,'selection':b.quality_selection_audit,
                     'internal_derivatives':b.quality_derivative_audits}
                    for b in blocks if getattr(b,'quality_mask',None) is not None]
    spatial_guards=[create_spatial_guard(meta,evals,i) for i in range(len(meta['targets']))] if static else []
    for e in evals:
        if hasattr(e,'release_values'):e.release_values()
        else:e.cache.clear();e.weak_cache.clear()
    del evals,blocks,y
    gc.collect()
    torch.cuda.empty_cache()
    class SelectionAlgebra(algebra_class(meta)):
        def key(self,index):
            if static:
                value=self.normalized(self.exprs[index])
                state_functions=[sp.Function(s)(*self.coords) for s in states]
                if not value.has(*state_functions):return 'ZERO'
            return super().key(index)
    selector.Algebra=SelectionAlgebra;selector.BEAM_WIDTH=a.beam;selector.TOP_GLOBAL=128;selector.TOP_PER_SIZE=32;selector.PER_BUDGET=4
    # A physics contract supplies the fit--complexity decision through its
    # Pareto frontier and one-standard-error rule.  The search stage therefore
    # uses no numerical complexity lambda in that mode.
    from .contract_runtime import split_search_contract
    contract_modes = split_search_contract(physics_contract)
    physics_active = bool(contract_modes['exact'] or contract_modes['approximate'])
    selection_penalty=0.0 if physics_active else a.complexity_penalty
    selector.PENALTY=selection_penalty
    physics_assess = None
    physics_support_admissible = None
    physics_coefficient_constraints = None
    if physics_active:
        from .physics import support_admissible
        from .contract_runtime import (assess_search_contract, split_search_contract,
                                           PhysicsContractCompiler)
        exact_physics_rules = split_search_contract(physics_contract)['exact']
        if a.robust_fit:
            raise ValueError('Physics contracts require ordinary constrained least squares')
        physics_assess = assess_search_contract
        physics_support_admissible = support_admissible
        physics_coefficient_constraints = PhysicsContractCompiler().compile
    def admissible_support(indices,coefs,branch_exprs,alg,target_index=0):
        if not static:return True
        return spatial_guards[target_index]([branch_exprs[i] for i in indices],coefs)
    def independent_support(indices,branch_exprs,target_index=0):
        check=(getattr(spatial_guards[target_index],'support_admissible',None)
               if static else None)
        spatial_ok=check is None or check([branch_exprs[index] for index in indices])
        if not spatial_ok or physics_assess is None:
            return spatial_ok
        target_name=meta['targets'][target_index].get('field','u')
        return physics_support_admissible([branch_exprs[index] for index in indices],
            exact_physics_rules,target_field=target_name,
            target_time_order=meta['targets'][target_index].get('time_order',1))

    def physics_fit_constraints(indices,branch_exprs,target_index=0):
        target=meta['targets'][target_index]
        return physics_coefficient_constraints(physics_contract,
            expressions=[branch_exprs[index] for index in indices],target_field=target.get('field','u'),
            target_time_order=target.get('time_order',1))

    def physics_support(indices, coefficients, branch_exprs, target_index=0):
        if physics_assess is None:
            return True
        target_name=meta['targets'][target_index].get('field','u')
        return bool(physics_assess(
            [{'expression': branch_exprs[index].pack(),
              'coefficient': float(coefficients[pos]) if pos < len(coefficients) else 1.0}
             for pos,index in enumerate(indices)],
            physics_contract, target_field=target_name,
            target_time_order=meta['targets'][target_index].get('time_order',1))['physics_valid'])
    # Parallel model families preserve simple algebraic paths when many
    # correlated transcendental approximants dominate a global beam.
    branches=[('algebraic_differential',[i for i,e in enumerate(exprs) if not (e.operators & {'Sin','Cos','Tanh','Exp','Div'})]),
              ('rational_differential',[i for i,e in enumerate(exprs) if not (e.operators & {'Sin','Cos','Tanh','Exp'})]),
              ('all_operators',list(range(len(exprs))))]
    branches=[row for i,row in enumerate(branches) if row[1] and not any(row[1]==old[1] for old in branches[:i])]
    # A proportional reserve remains valid for short in-process searches.
    # The former unconditional ten-second reserve could put this deadline
    # before the start of a sub-ten-second call.
    final_reserve=min(max(0.02,float(a.final_reserve)),max(0.02,a.seconds*.08))
    selection_deadline=started+a.seconds-final_reserve
    paths=[[] for _ in meta['targets']]
    # Evaluate singleton models before the combinatorial search. These are
    # genuine fitted candidates and survive a later time-budget interruption.
    # Training and validation use disjoint rows throughout.
    singleton_started=time.perf_counter()
    singleton_deadline=(singleton_started+.1*max(0.,selection_deadline-singleton_started)
                        if static and a.budgeted_selection else None)
    singleton_audits=[]
    for qi in range(len(meta['targets'])):
        now=time.perf_counter()
        target_deadline=(now+max(0.,singleton_deadline-now)/(len(meta['targets'])-qi)
                         if singleton_deadline is not None else selection_deadline)
        paths[qi]=singleton_checkpoints(rawtable,yn[:,qi],exprs,ntrain,selection_penalty,
            guard=spatial_guards[qi] if static else None,
            deadline=target_deadline if a.budgeted_selection else None,
            physics_guard=(lambda ids,coef,qi=qi:physics_support(ids,coef,exprs,qi))
                          if physics_assess is not None else None,
            coefficient_constraints=(lambda ids,qi=qi:physics_fit_constraints(ids,exprs,qi))
                                    if physics_assess is not None else None)
        if static:
            finished=time.perf_counter()
            singleton_audits.append({'target':meta['targets'][qi]['field'],
                'budget_seconds':max(0.,target_deadline-now) if a.budgeted_selection else None,
                'elapsed_seconds':finished-now,
                'deadline_exhausted':bool(a.budgeted_selection and finished>=target_deadline),
                'remaining_selection_seconds':max(0.,selection_deadline-finished),
                'retained_admissible_candidates':len(paths[qi])})
    completed_families=[]
    for bi,(name,ids) in enumerate(branches):
        if not ids:continue
        if a.budgeted_selection and time.perf_counter()>=selection_deadline:
            break
        branch_exprs=[exprs[i] for i in ids];branch_algebra=SelectionAlgebra(branch_exprs)
        # Validation ranks completed models, without pruning later families.
        complexity_bounds=None
        print(json.dumps({'stage':'model_family','family':name,'columns':len(ids)}),flush=True)
        now=time.perf_counter()
        branch_deadline=(now+max(0.0,(selection_deadline-now)/(len(branches)-bi))
                         if a.budgeted_selection else
                         now+max(120,(started+a.seconds-now)/(len(branches)-bi)))
        try:
            _,branch_paths=selector.select_equations(torch.from_numpy(rawtable[:,ids]),torch.from_numpy(yn),branch_exprs,ntrain,a.device,
                max_terms=a.max_terms,rank_partial=bool(getattr(a,"rank_partial",False)),deadline=branch_deadline,max_condition=selector.MAX_DESIGN_CONDITION,fit_method=a.fit_method,
                final_admissible=[(lambda support,coefs,qi=qi:
                                   admissible_support(support,coefs,branch_exprs,branch_algebra,qi)
                                   and physics_support(support,coefs,branch_exprs,qi))
                                  for qi in range(len(meta['targets']))]
                                  if (static or physics_assess is not None) else None,
                support_is_independent=[(lambda support,qi=qi:
                                         independent_support(support,branch_exprs,qi))
                                        for qi in range(len(meta['targets']))]
                                        if (static or physics_assess is not None) else None,
                complexity_bounds=complexity_bounds,swap_rounds=a.swap_rounds,swap_beam=a.swap_beam,
                robust_fit=a.robust_fit,huber_delta=a.huber_delta,irls_iterations=a.irls_iterations,
                coefficient_constraints=[(lambda ids,qi=qi:physics_fit_constraints(ids,branch_exprs,qi))
                                         for qi in range(len(meta['targets']))]
                                        if physics_assess is not None else None)
        except RuntimeError as error:
            if str(error) != 'No finite validation candidate':
                raise
            # An empty family must not discard candidates from other families.
            print(json.dumps({'stage':'model_family_empty','family':name,'reason':str(error)}),flush=True)
            continue
        for qi,entries in enumerate(branch_paths):
            if static:entries=admissible_static_rows(entries,spatial_guards[qi],selection_deadline)
            for entry in entries:entry['search_branch']=name
            paths[qi].extend(entries)
        completed_families.append(name)
        if a.budgeted_selection:
            checkpoint={
                'case':a.case,'method':'DEDUCE','run_id':a.run_id,'variant':a.variant,
                'seed':a.seed,'config':vars(a),'status':'branch_checkpoint',
                'data_hash':meta['data_sha256'],'metadata_hash':metadata_hash,
                'source_hashes':source_hashes,'targets':meta['targets'],
                'completed_families':list(completed_families),
                'singleton_admissibility_budget':singleton_audits,
                'selected':[min(rows,key=lambda r:(r['score'],r['complexity'],r['validation_relative_mse']))
                            if rows else None for rows in paths],
                'wall_seconds':time.perf_counter()-started,
                'enumeration_seconds':enumeration_s,'generated_evaluated':total,
                'selection_rule':('physics_admissibility_pareto_then_one_standard_error_complexity'
                                  if physics_active else a.pareto_rule),
            }
            if physics_active:
                # Final grouped validation selection has not run at this checkpoint.
                checkpoint['selection_rule']='pending_final_grouped_physics_selection'
                checkpoint['selection_finalized']=False
            pending_checkpoint=out/'branch_checkpoint.pending.json'
            out_json(pending_checkpoint,checkpoint)
            pending_checkpoint.replace(out/'branch_checkpoint.json')
    selected=[];fronts=[];retained_branches=[];search_candidate_retention_audits={};spatial_guard_fallbacks=[]
    for i,entries in enumerate(paths):
        if static:
            entries=admissible_static_rows(entries,spatial_guards[i],selection_deadline)
            if not entries:
                guard=spatial_guards[i]
                error=RuntimeError('No admissible static equation for '+meta['targets'][i]['field'])
                error.static_admissibility={
                    'target':meta['targets'][i], 'guarded_candidates':0,
                    'training_only':True,**static_guard_audit(guard)}
                raise error
        target_field=meta['targets'][i].get('field','u')
        chosen,front=pareto_select(entries,rawtable,yn[:,i],exprs,ntrain,
                                   'minimum_residual' if a.variant=='no_pareto' else a.pareto_rule,
                                   val_groups, physics_contract=physics_contract,
                                   target_field=target_field,
                                   target_time_order=meta['targets'][i].get('time_order',1))
        selected.append(chosen);fronts.append(front)
        # Use the same bounded family competition as the in-process adapter.
        # Preserve the selected model and the simplest Pareto model explicitly.
        retention_audit={}
        retained=retain_search_candidates(chosen,front,entries,8,audit=retention_audit)
        retained_branches.append(retained)
        search_candidate_retention_audits[str(i)]=retention_audit
    conservation_audits=[]
    if a.conservation_audit:
        for target_index,row in enumerate(selected):
            target=meta['targets'][target_index]
            conservation_audits.append(audit_terms(
                unpack_selected_terms(row),
                state_name=target.get('field','u'),
                axis=a.conservation_axis or (meta.get('spatial_axes') or ['x'])[0]))
    result={'case':a.case,'method':'DEDUCE','run_id':a.run_id,'variant':a.variant,'seed':a.seed,'config':vars(a),'data_hash':meta['data_sha256'],
      'metadata_hash':metadata_hash,
      'targets':meta['targets'],'selected':selected,'pareto_fronts':fronts,'candidate_branches':retained_branches,
      'search_candidate_retention_audits':search_candidate_retention_audits,'manifold':manifold,'layers':stats,
      'training_design_condition_limit':selector.MAX_DESIGN_CONDITION,
      'observation_quality_audits':quality_audits,
      'generated_evaluated':total,'finite_unique_columns':evaluated_columns,
      'generated_finite_columns':generated_finite_columns,'selection_columns':len(exprs),
      'resource_allocation':{'observed_values':observed_values,'prefix_cap_used':memory_prefix_cap,
                             'decision_batch_used':decision_batch,'compute_batch_used':compute_batch,
                             'legacy_chunk_used':legacy_chunk,'workspace_gib':a.workspace_gib,
                             'prefix_offload_to_host':offload},
      'shared_computation':shared_counts,
      'discretization':meta.get('discretization',{'type':'continuous_weak_projection'}),
      'spatial_contribution_checks':[static_guard_audit(g) for g in spatial_guards],
      'spatial_guard_fallbacks':spatial_guard_fallbacks,
      'singleton_admissibility_budget':singleton_audits,
      'conservation_audits':conservation_audits,
      'enumeration_seconds':enumeration_s,'wall_seconds':time.perf_counter()-started,
      'peak_gpu_bytes':torch.cuda.max_memory_allocated(a.device) if str(a.device).startswith('cuda') else 0,'scheduler':{'mode':mode,'updates':len(scheduler.log),'positive_rewards':sum(x['reward']>0 for x in scheduler.log)},
      'source_hashes':source_hashes,
      'target_unit_filter':sorted([list(u) for u in target_unit_filter]) if target_unit_filter else None,
      'selection_rule':('physics_admissibility_pareto_then_one_standard_error_complexity'
                        if physics_active else
                        a.pareto_rule if a.variant!='no_pareto' else 'minimum_residual'),
      'physics_contract':physics_contract,
      'effective_complexity_penalty':selection_penalty,
      'robust_fit':a.robust_fit,'huber_delta':a.huber_delta,'irls_iterations':a.irls_iterations,
      }
    if a.budgeted_selection:
        result['completed_families']=completed_families
        result['selection_termination']=('all_families_completed' if len(completed_families)==len(branches)
                                         else 'wall_budget_reached')
    out_json(out/'scheduler.json',scheduler.log)
    out_json(out/'candidates.json',{'expressions':[e.pack() for e in exprs],'ntrain':ntrain})
    selected_keys={t['text'] for front in fronts for row in front for t in row['terms']}
    saved_ids=list(range(len(exprs))) if a.save_full_features else [i for i,e in enumerate(exprs) if e.text() in selected_keys]
    np.savez_compressed(out/'weak_features.npz',table=rawtable[:,saved_ids],target=yn,indices=saved_ids)
    result['wall_seconds']=time.perf_counter()-started
    result['saved_feature_columns']=len(saved_ids)
    out_json(out/'result.json',result)
    print(json.dumps({'stage':'complete','out':str(out/'result.json'),'wall_seconds':result['wall_seconds']}),flush=True)
    return result
