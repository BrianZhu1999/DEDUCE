"""Exact covariance constraints on the twelve data-derived tensors; no field equation as input."""
import argparse
import gzip
import hashlib
import json
import os
import platform
import resource
import sys
import time
from fractions import Fraction as Q
from itertools import combinations_with_replacement, permutations, product
from pathlib import Path
from random import Random

import numpy as np
import sympy as sp

D = range(4)
PAIRS = tuple(combinations_with_replacement(D, 2))
BLOCKS = ('time','mixed','trace','stf')
TRAIN_SEEDS = (610103,610139)
TEST_SEEDS = (620151,620239,620311)


def serialize(x):
    if isinstance(x, np.ndarray):
        return serialize(x.tolist())
    if isinstance(x, (list,tuple)):
        return [serialize(v) for v in x]
    return str(x)


def dump(path, data):
    with path.open('x') as f:
        json.dump(data,f,separators=(',',':'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def general_jacobian(rng):
    while True:
        J=np.array([[rng.randint(-2,2) for _ in D] for _ in D],dtype=object)
        if 1 <= abs(sp.Matrix(J.tolist()).det()) <= 25 and np.any(J[0,1:]) and np.any(J[1:,0]):
            return J


def linear_maps():
    boost=np.array([[Q(5,4),Q(3,4),0,0],[Q(3,4),Q(5,4),0,0],[0,0,1,0],[0,0,0,1]],dtype=object)
    eta=np.diag([-1,1,1,1])
    assert np.array_equal(boost.T@eta@boost,eta)
    shear=np.eye(4,dtype=object)
    shear[0,2]=Q(2,3)
    shear[1,0]=-1
    scale=np.diag(np.array([Q(3,2),-1,2,Q(2,3)],dtype=object))
    return [('boost',boost),('shear',shear),('scale_reflect',scale),('dense',general_jacobian(Random(613104)))]


def full_map(seed):
    rng=Random(seed)
    J=general_jacobian(rng)
    derivatives=[]
    for degree in (2,3):
        array=np.zeros((4,)*(degree+1),dtype=object)
        for a in D:
            for slots in combinations_with_replacement(D,degree):
                value=Q(rng.choice((-3,-2,-1,1,2,3)),rng.choice((1,2,3)))
                for ordering in set(permutations(slots)):
                    array[(a,)+ordering]=value
        derivatives.append(array)
    return J,*derivatives


def jacobian_series_check(field,J,H,U,changed):
    g,dg,ddg=(field[k] for k in ('g','dg','ddg'))
    # Coefficients of the source metric and of its pullback along z=t w.
    # The ten lines polarize the quadratic Taylor coefficient.
    for c,d in PAIRS:
        w=np.array([int(i in (c,d)) for i in D],dtype=object)
        v=J@w
        h=np.array([sum(H[a,i,j]*w[i]*w[j] for i,j in product(D,repeat=2)) for a in D],dtype=object)
        j1=sum(H[:,:,k]*w[k] for k in D)
        j2=sum(U[:,:,i,j]*w[i]*w[j] for i,j in product(D,repeat=2))*Q(1,2)
        gs=(g,sum(dg[:,:,i]*v[i] for i in D),
            (sum(ddg[:,:,i,j]*v[i]*v[j] for i,j in product(D,repeat=2))+sum(dg[:,:,i]*h[i] for i in D))*Q(1,2))
        js=(J,j1,j2)
        coeff=[sum(js[i].T@gs[j]@js[k-i-j] for i in range(k+1) for j in range(k-i+1)) for k in range(3)]
        assert np.array_equal(coeff[0],changed['g'])
        assert np.array_equal(coeff[1],sum(changed['dg'][:,:,i]*w[i] for i in D))
        assert np.array_equal(2*coeff[2],sum(changed['ddg'][:,:,i,j]*w[i]*w[j] for i,j in product(D,repeat=2)))


def projected(table,basis,field):
    numerator,denominator=table.exact_physical(field)
    values=np.empty((len(basis),4,4),dtype=object)
    for k,vector in enumerate(basis):
        for row,(i,j) in enumerate(PAIRS):
            value=sum(numerator[row][col]*coef for col,coef in vector)/denominator
            values[k,i,j]=values[k,j,i]=value
    return values


def rows(values):
    return [[str(v[i,j]) for v in values] for i,j in PAIRS]


def difference(table,basis,new,base,J):
    left=projected(table,basis,new)
    right=np.array([J.T@t@J for t in base],dtype=object)
    return dict(evaluate_transformed_inputs=rows(left),pullback_outputs=rows(right),difference=rows(left-right))


def dereference(matrix,weights):
    return [[j,str(x)] for j,x in enumerate(matrix*weights) if x]


def run(archive,out):
    sys.dont_write_bytecode=True
    started=time.perf_counter()
    out.mkdir(exist_ok=False)
    p4=archive/'spatial'
    formal=p4/'formal'
    kernel=out.parent/'relations/kernel12.json'
    jets=archive/'matter/frozen/coordinates.py'
    paths=[kernel,formal/'library.json',formal/'poly_terms.json.gz',p4/'verify.py',p4/'lower.py',p4/'frozen/jet_numeric.py',jets]
    hashes={str(p):sha(p) for p in paths}
    sys.path.insert(0,str(p4))
    sys.path.insert(0,str(jets.parent))
    from verify import pull, rational_seed
    from lower import PolynomialTable
    from coordinates import pullback
    table=PolynomialTable(formal)
    sparse=json.loads(kernel.read_bytes())
    basis=[[(j,Q(q)) for j,q in v] for b in BLOCKS for v in sparse[b]]
    coefficients=sp.zeros(len(table.columns),len(basis))
    for k,v in enumerate(basis):
        for j,q in v:
            coefficients[j,k]=q
    assert coefficients.rank()==len(basis)==12
    maps=linear_maps()
    linear_records=[]
    rank_history=[]
    stacked=sp.zeros(0,len(basis))
    for seed in TRAIN_SEEDS:
        field=rational_seed(seed)
        base=projected(table,basis,field)
        assert any(np.any(x) for x in base)
        for name,J in maps:
            assert sp.Matrix(J.tolist()).det()!=0
            new={k:pull(v,J) for k,v in field.items()}
            results=difference(table,basis,new,base,J)
            stacked=stacked.col_join(sp.Matrix(results['difference']).applyfunc(sp.Rational))
            rank_history.append(dict(seed=seed,map=name,rows=stacked.rows,rank=stacked.rank()))
            linear_records.append(dict(seed=seed,map=name,J=serialize(J),**results))
        dump(out/f'linear_sample_{seed}.json',{k:serialize(v) for k,v in field.items()})
    dump(out/'linear_constraints.json',dict(pairs=PAIRS,records=linear_records,cumulative=rank_history))
    null=stacked.nullspace()
    assert len(null)+stacked.rank()==len(basis)
    for v in null:
        assert stacked*v==sp.zeros(stacked.rows,1)
    basis731=[dereference(coefficients,v) for v in null]
    frozen=out/'covariant.json'
    dump(frozen,dict(basis12=[[str(x) for x in v] for v in null],basis731=basis731))
    freeze_digest=sha(frozen)
    print('Linear constraints frozen',stacked.shape,stacked.rank(),len(null),freeze_digest,flush=True)
    linear_elapsed=time.perf_counter()-started
    # New maps and independent off-shell fields enter only after freezing.
    basis2=[[(j,Q(q)) for j,q in v] for v in basis731]
    checks=[]
    for seed in TEST_SEEDS:
        field=rational_seed(seed)
        base=projected(table,basis2,field)
        assert all(np.any(x) for x in base)
        J,H,U=full_map(seed+130)
        g,dg,ddg=pullback(*(field[k] for k in ('g','dg','ddg')),J,H,U)
        new=dict(g=g,dg=dg,ddg=ddg,T=J.T@field['T']@J)
        jmat=sp.Matrix(J.tolist())
        assert sp.Matrix(g.tolist()).inv()==jmat.inv()*sp.Matrix(field['g'].tolist()).inv()*jmat.inv().T
        jacobian_series_check(field,J,H,U,new)
        diffeomorphism=difference(table,basis2,new,base,J)
        transformed_linear={k:pull(v,J) for k,v in field.items()}
        linear=difference(table,basis2,transformed_linear,base,J)
        for residuals in [linear,diffeomorphism]:
            assert all(Q(z)==0 for row in residuals['difference'] for z in row)
        checks.append(dict(seed=seed,field={k:serialize(v) for k,v in field.items()},J=serialize(J),H=serialize(H),U=serialize(U),
                       transformed_field={k:serialize(v) for k,v in new.items()},output_before=rows(base),
                       linear=linear,nonlinear=diffeomorphism))
    dump(out/'independent_maps.json',dict(pairs=PAIRS,records=checks))
    assert freeze_digest==sha(frozen) and hashes=={str(p):sha(p) for p in paths}
    dump(out/'resources.json',dict(inputs_sha256=hashes,source_sha256=sha(Path(__file__)),hostname=platform.node(),
         python=sys.version,cpu_model=next(x.split(':',1)[1].strip() for x in Path('/proc/cpuinfo').read_text().splitlines() if x.startswith('model name')),
         blas_threads=os.getenv('OPENBLAS_NUM_THREADS'),linear_matrix_shape=list(stacked.shape),linear_rank=stacked.rank(),
         dimension=len(null),cumulative=rank_history,linear_seconds=linear_elapsed,elapsed_seconds=time.perf_counter()-started,
         peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,kernel_sha256=freeze_digest,
         new_linear_checks=len(TEST_SEEDS)*10*len(null),new_nonlinear_checks=len(TEST_SEEDS)*10*len(null)))
    print('Finished independent checks',flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--archive',type=Path,default=Path(__file__).resolve().parent / 'inputs')
    ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args()
    run(a.archive.resolve(),a.out.resolve())
