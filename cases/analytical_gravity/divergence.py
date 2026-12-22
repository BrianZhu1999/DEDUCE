"""Exact covariant divergence of a frozen component-polynomial tensor space."""
import argparse
import gzip
import hashlib
import itertools
import json
import math
import os
import platform
import random
import resource
import sys
import time
from collections import defaultdict
from fractions import Fraction as Q
from pathlib import Path

import numpy as np
import sympy as sp

D = range(4)
PAIRS = list(itertools.combinations_with_replacement(D, 2))
SEEDS = (631011, 631019, 631027)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, obj):
    with path.open("x") as f:
        json.dump(obj, f, separators=(",", ":"))


def serial(arr):
    if isinstance(arr, np.ndarray):
        arr = arr.tolist()
    if isinstance(arr, (list, tuple)):
        return [serial(v) for v in arr]
    return str(arr)


def random_jet(rational_seed, seed):
    arr = {k:np.vectorize(Q, otypes=[object])(v) for k,v in rational_seed(seed).items()}
    rng = random.Random(seed+7439)
    third = np.zeros((4,4,4,4,4), dtype=object)
    dT = np.zeros((4,4,4), dtype=object)
    for i,j in PAIRS:
        for triple in itertools.combinations_with_replacement(D,3):
            val = Q(rng.randint(-11,11),rng.randint(1,5))
            for perm in set(itertools.permutations(triple)):
                third[(i,j,*perm)] = third[(j,i,*perm)] = val
        for a in D:
            dT[i,j,a] = dT[j,i,a] = Q(rng.randint(-7,7),rng.randint(1,5))
    arr.update(dddg=third,dT=dT)
    return arr


def connection(ginv, dg):
    first_kind = np.empty((4,4,4), dtype=object)
    for a,b,c in itertools.product(D,repeat=3):
        first_kind[a,b,c] = (dg[a,b,c]+dg[a,c,b]-dg[b,c,a])*Q(1,2)
    return (ginv @ first_kind.reshape(4,16)).reshape(4,4,4)


def geometry(arr):
    u = np.array(sp.Matrix(arr['g'].tolist()).inv().applyfunc(Q).tolist(), dtype=object)
    u = np.vectorize(Q,otypes=[object])(u)
    arr['gi'] = u
    du = np.stack([-u@arr['dg'][:,:,a]@u for a in D], axis=-1)
    return du, connection(u, arr['dg'])


def compiled_parts(arrfile, basis, library):
    # Combine entries before differentiation; only frozen matter families contain T.
    parts = []
    used = set()
    for direction in basis:
        polynomials = [[defaultdict(Q) for _ in PAIRS] for _ in range(2)]
        for col, weight in direction:
            material = library[col]['family'] in ('T','gTrT')
            for row,mon,n,d in arrfile['columns'][col]:
                polynomials[int(material)][row][mon] += Q(weight)*Q(n,d)
        for p in polynomials:
            for j,row in enumerate(p):
                p[j] = [(mon,v) for mon,v in row.items() if v]
                used.update(mon for mon,_ in p[j])
        parts.append(polynomials)
    return parts, sorted(used)


def atom_products(raw, used, arr, du):
    # Use one denominator for atom values and first derivatives, and evaluate as integers.
    derivatives = dict(g=arr['dg'],gi=du,dg=arr['ddg'],ddg=arr['dddg'],T=arr['dT'])
    values = []
    jets = []
    for atom in raw['atoms']:
        kind = atom['kind']
        ix = tuple(atom['idx'])
        values.append(arr[kind][ix])
        jets.append(derivatives[kind][ix])
    den = math.lcm(*(Q(v).denominator for v in itertools.chain(values,*jets)))
    nums = [int(v*den) for v in values]
    dnums = [[int(v*den) for v in drow] for drow in jets]
    width = max(len(raw['monomials'][m]) for m in used)
    prods = {}
    for m in used:
        slots = raw['monomials'][m]
        pad = den ** (width-len(slots))
        factors = [nums[i] for i in slots]
        val = math.prod(factors)*pad
        deriv = [0]*4
        for k,i in enumerate(slots):
            mult = math.prod(factors[:k]+factors[k+1:])*pad
            for a in D:
                deriv[a] += mult*dnums[i][a]
        prods[m] = [val,*deriv]
    return prods, den**width


def value_and_gradient(poly, products, denom):
    val = np.empty((4,4),dtype=object)
    grad = np.empty((4,4,4),dtype=object)
    for (i,j),terms in zip(PAIRS,poly):
        d = math.lcm(*(q.denominator for _,q in terms))
        total = [0]*5
        for mon,q in terms:
            w = int(q*d)
            for a,v in enumerate(products[mon]):
                total[a] += w*v
        reduced = [Q(v,denom*d) for v in total]
        val[i,j] = val[j,i] = reduced[0]
        grad[i,j,:] = grad[j,i,:] = reduced[1:]
    return val, grad


def divergence(tensor, gradient, u, gamma):
    result = []
    for b in D:
        total = 0
        for a,c in itertools.product(D,repeat=2):
            cov = gradient[c,b,a] - sum(gamma[d,a,c]*tensor[d,b]+gamma[d,a,b]*tensor[c,d] for d in D)
            total += u[a,c]*cov
        result.append(total)
    return np.array(result,dtype=object)


def density_divergence(tensor, gradient, u, du, dg):
    # Independent mixed-tensor volume-density formula for symmetric covariant tensors.
    mixed, raised = u@tensor, u@tensor@u
    grad_mixed = [du[:,:,a]@tensor+u@gradient[:,:,a] for a in D]
    vol = [np.trace(u@dg[:,:,a])*Q(1,2) for a in D]
    return np.array([sum(grad_mixed[a][a,b]+vol[a]*mixed[a,b] for a in D)
                     -np.trace(raised@dg[:,:,b])*Q(1,2) for b in D],dtype=object)


def bianchi_check(arr,du,gamma):
    # Differentiate the Levi-Civita connection twice independently of the candidate polynomials.
    u, dg, ddg, third = (arr[k] for k in ('gi','dg','ddg','dddg'))
    dgamm = np.empty((4,4,4,4),dtype=object)
    ddgamm = np.empty((4,4,4,4,4),dtype=object)
    for a in D:
        dgamm[:,:,:,a] = connection(du[:,:,a],dg) + connection(u,ddg[:,:,:,a])
        for b in D:
            ddu = -(du[:,:,b]@dg[:,:,a]@u + u@ddg[:,:,a,b]@u + u@dg[:,:,a]@du[:,:,b])
            ddgamm[:,:,:,a,b]=(connection(ddu,dg)+connection(du[:,:,a],ddg[:,:,:,b])
                +connection(du[:,:,b],ddg[:,:,:,a])+connection(u,third[:,:,:,a,b]))
    ric = np.empty((4,4),dtype=object)
    dric = np.empty((4,4,4),dtype=object)
    for m,n in itertools.product(D,repeat=2):
        ric[m,n] = sum(dgamm[a,m,n,a]-dgamm[a,m,a,n] for a in D)
        ric[m,n] += sum(gamma[a,a,b]*gamma[b,m,n]-gamma[a,n,b]*gamma[b,m,a] for a,b in itertools.product(D,repeat=2))
        for k in D:
            dric[m,n,k] = sum(ddgamm[a,m,n,a,k]-ddgamm[a,m,a,n,k] for a in D)
            dric[m,n,k] += sum(dgamm[a,a,b,k]*gamma[b,m,n]+gamma[a,a,b]*dgamm[b,m,n,k]
                        -dgamm[a,n,b,k]*gamma[b,m,a]-gamma[a,n,b]*dgamm[b,m,a,k] for a,b in itertools.product(D,repeat=2))
    assert np.array_equal(ric,ric.T)
    scalar = np.trace(u@ric)
    dscalar = np.array([np.trace(du[:,:,a]@ric + u@dric[:,:,a]) for a in D],dtype=object)
    divric = divergence(ric,dric,u,gamma)
    assert np.array_equal(2*divric, dscalar)
    return {"scalar_curvature":str(scalar),"scalar_curvature_gradient":serial(dscalar),
            "ricci_divergence":serial(divric)}


def matrix24(mtx):
    with mtx.open() as stream:
        rows = [line.split() for line in stream if not line.startswith('%')]
    n,m,nnz = map(int,rows[0])
    assert (n,m)==(731,24) and len(rows)-1==nnz
    mat = sp.zeros(n,m)
    for i,j,w in rows[1:]:
        mat[int(i)-1,int(j)-1] += sp.Rational(int(w),2)
    return mat


def main(covariant, out, archive):
    out.mkdir(exist_ok=False)
    started = time.perf_counter()
    p4=archive/'spatial'
    sys.path.insert(0,str(p4))
    from verify import rational_seed
    formal=p4/'formal'
    rawfile,libfile,mtx=(formal/s for s in ('poly_terms.json.gz','library.json','mapping_24.mtx'))
    listed=[rawfile,libfile,mtx,covariant,p4/'verify.py',p4/'frozen/jet_numeric.py',Path(__file__)]
    inputs={str(p.resolve()):sha(p) for p in listed}
    raw=json.loads(gzip.decompress(rawfile.read_bytes()))
    library=json.loads(libfile.read_bytes())['columns']
    base=json.loads(covariant.read_bytes())
    basis=base['basis731']
    parts,used=compiled_parts(raw,basis,library)
    rows=[]
    checks=[]
    saved=[]
    for seed in SEEDS:
        arr=random_jet(rational_seed,seed)
        saved.append({'seed':seed,**{k:serial(v) for k,v in arr.items()}})
        du,gamma=geometry(arr)
        products,den=atom_products(raw,used,arr,du)
        geo,mat=[],[]
        for direction in parts:
            partial=[]
            for piece in direction:
                tensor,gradient=value_and_gradient(piece,products,den)
                r=divergence(tensor,gradient,arr['gi'],gamma)
                assert np.array_equal(r,density_divergence(tensor,gradient,arr['gi'],du,arr['dg']))
                partial.append(r)
            geo.append(partial[0])
            mat.append(partial[1])
        rows.extend(zip(*geo))
        matter=divergence(arr['T'],arr['dT'],arr['gi'],gamma)
        assert np.array_equal(matter,density_divergence(arr['T'],arr['dT'],arr['gi'],du,arr['dg']))
        checks.append({'seed':seed, 'geometric_divergences':serial(geo),'material_divergences':serial(mat),
             'stress_divergence':serial(matter),'cumulative_rank':sp.Matrix(rows).rank()})
    A=sp.Matrix(rows)
    ker=A.nullspace()
    write(out/'jets.json',saved)
    write(out/'constraint.json',{'shape':A.shape,'rows':serial(A.tolist()),'rank':A.rank(),
          'rank_after_each_jet':[x['cumulative_rank'] for x in checks], 'columns':'covariant basis stored order',
          'row_order':'seed then covector index','kernel':[serial(v[:]) for v in ker],
          'pivot_row_indices':list(A.T.rref()[1]),'pilot_seed':SEEDS[0]})
    if len(ker)!=1:
        raise ValueError('Exact divergence left %d directions; see constraint.json' % len(ker))
    L=sp.zeros(731,len(basis))
    for j,v in enumerate(basis):
        for i,q in v:
            L[i,j]=sp.Rational(q)
    c=L*ker[0]
    embed=matrix24(mtx)
    underlying,params=embed.gauss_jordan_solve(c)
    assert params.rows==0 and embed*underlying==c and underlying[0]!=0
    factor=sp.Rational(-1,2)/underlying[0]
    weights=ker[0]*factor
    original=underlying*factor
    coefficients731=L*weights
    coefficients12=sp.Matrix(base['basis12']).applyfunc(sp.Rational).T*weights
    assert A*weights==sp.zeros(A.rows,1)
    result={'coeff2':serial(weights[:]),'coeff12':serial(coefficients12[:]),'coeff24':serial(original[:]),
            'coeff731':[[i,str(q)] for i,q in enumerate(coefficients731) if q],
            'normalization':'O01 = -1/2, global 731 indices zero based','covariant_sha256':sha(covariant),
            'divergence_matrix_sha256':sha(out/'constraint.json')}
    write(out/'final.json',result)
    material_coefficient = original[22]
    assert original[23]==0 and material_coefficient!=0
    for detail in checks:
        arr=random_jet(rational_seed,detail['seed'])
        du,gamma=geometry(arr)
        def weighted(key):
            return sp.Matrix(detail[key]).applyfunc(sp.Rational).T*weights
        geodiv=weighted('geometric_divergences')
        matdiv=weighted('material_divergences')
        direct=sp.Matrix(detail['stress_divergence']).applyfunc(sp.Rational)
        assert geodiv.is_zero_matrix and matdiv==material_coefficient*direct and any(direct)
        detail.update(final_geometry=serial(geodiv[:]),final_total=serial((matdiv+geodiv)[:]),
                      stress_multiplier=str(material_coefficient),bianchi=bianchi_check(arr,du,gamma))
    write(out/'checks.json',checks)
    assert all(sha(Path(p))==v for p,v in inputs.items())
    write(out/'receipt.json',{'host':platform.node(),'python':sys.version,'seeds':SEEDS,'input_sha256':inputs,
        'elapsed_s':time.perf_counter()-started,'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        'threads':{k:os.getenv(k) for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS')},
        'counts':{'compiled_monomials':len(used),'third_metric_independent_slots':200,'stress_derivative_slots':40},
        'final_sha256':sha(out/'final.json')})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--covariant',required=True,type=Path)
    parser.add_argument('--out',required=True,type=Path)
    parser.add_argument('--archive',type=Path,default=Path(__file__).resolve().parent / 'inputs')
    args=parser.parse_args()
    main(args.covariant,args.out,args.archive)
