"""Compile the normal-coordinate covariance constraint in the original contraction basis."""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction as Q
from itertools import product, chain
import json
from pathlib import Path
import platform
import resource
import time

import sympy as sp
from syntax9 import FAMILIES, all_orbits, historical_module, id_for, permutations_of_slots


def christ(i,j,p):
    # Twice the first-kind connection with first slot p.
    return [((p,i,j),1), ((p,j,i),1), ((i,j,p),-1)]


def pulled(i,j,k,l,p):
    # Chain rule for identity linear part, quadratic part -Gamma, cubic part zero.
    yield ((i,j,k,l),), Q(1)
    for x,y,z,w in ((i,k,j,l),(i,l,j,k)):
        for (a,v),(b,u) in product(christ(x,y,p),christ(z,w,p)):
            yield (a,b), Q(v*u,4)
    for x,y,remainder in ((i,k,(p,j,l)),(j,k,(i,p,l)),(i,l,(p,j,k)),(j,l,(i,p,k)),(k,l,(i,j,p))):
        for a,v in christ(x,y,p):
            yield (a,remainder), Q(-v,2)


def normal_atom(labels,p):
    i,j,k,l=labels
    terms=Counter()
    for order,scale in [((i,j,k,l),2),((k,l,i,j),2),((i,k,j,l),-1),
                        ((i,l,j,k),-1),((j,k,i,l),-1),((j,l,i,k),-1)]:
        for factors,w in pulled(*order,p):
            factors=tuple(sorted(tuple(sorted(f[:2])+sorted(f[2:])) for f in factors))
            terms[factors]+=w*Q(scale,6)
    return [(f,w) for f,w in terms.items() if w]


def orbit_id(factors,look):
    factors=tuple(sorted(factors,key=lambda f:-len(f)))
    family=tuple(len(f)-2 for f in factors)
    positions=defaultdict(list)
    for i,label in enumerate(chain.from_iterable(factors)):
        positions[label].append(i)
    n=sum(map(len,factors))
    if 'a' in positions:
        positions['a'].append(n)
        positions['b'].append(n+1)
    else:
        positions['@']=[n,n+1]
    assert all(len(v)==2 for v in positions.values())
    return family,look[family][id_for(positions.values())]


def compile_lift(pattern,look):
    atoms=[normal_atom(f,'xy'[i]) for i,f in enumerate(pattern.lstrip('@').split(',')) if f]
    weights=Counter()
    for v in product(*atoms):
        factors=list(chain.from_iterable(f for f,_ in v))
        w=sp.prod(t for _,t in v)
        weights[orbit_id(factors,look)]+=w
    return {k:v for k,v in weights.items() if v}


def rows(mat):
    return [[i,j,str(v)] for (i,j),v in sorted(mat.todok().items())]


def read(path):
    return json.loads(path.read_bytes())


def main(dim,base,out,history):
    out.mkdir()
    t=time.perf_counter()
    normal=read(base/f'normal{dim}/basis.json')['groups']
    conserved=read(base/f'div{dim}/kernel.json')
    syntax=base/f'syntax{dim}'
    certdir=base/f'syntax{dim}_cert'
    hist=historical_module(history)
    lookup, certificates, ranks = {},{},{}
    for f in FAMILIES:
        name='D'+''.join(map(str,f)) if f else 'g'
        listed=read(syntax/(name+'_orbits.json'))
        expected=len(listed)
        reps,lookup[f]=all_orbits(hist,f,list(permutations_of_slots(f)),expected,[])
        assert all(a['slot_pairs']==[list(e) for e in b['slot_pairs']] for a,b in zip(listed,reps))
        certificates[f]=read(certdir/(name+'_basis.json'))
    for order_s,spec in normal.items():
        order=int(order_s)
        allp=spec['patterns']
        basis=spec['basis']
        raw=[(f,j) for f in FAMILIES if sum(f)==order for j in certificates[f]['pivots']]
        addr={p:i for i,p in enumerate(raw)}
        n,k=len(raw),len(basis)
        restrict=sp.MutableSparseMatrix(k,n,{})
        for pat,coord in zip(allp,spec['column_coordinates']):
            parts=[tuple(s) for s in pat.lstrip('@').split(',') if s]
            key=orbit_id(parts,lookup)
            if key in addr:
                for j,val in enumerate(coord):
                    if val!='0':
                        restrict[j,addr[key]]=sp.Rational(val)
        lift=sp.MutableSparseMatrix(n,k,{})
        for j,pattern in enumerate(basis):
            for (family,idx),weight in compile_lift(pattern,lookup).items():
                for ix,a,b in certificates[family]['reduce'][idx]:
                    lift[addr[family,ix],j]+=sp.Rational(a,b)*weight
        assert restrict*lift==sp.eye(k)
        constraint=sp.SparseMatrix.eye(n)-lift*restrict
        assert constraint*lift==sp.zeros(n,k)
        # For a projection I-LR with RL=I, complementary minors factor into k-by-k minors.
        omit_rows=list(restrict.rref()[1])
        omit_cols=list(lift.T.rref()[1])
        sign=(-1)**(sum(omit_rows)+sum(omit_cols))
        det=sign*restrict[:,omit_rows].det()*lift[omit_cols,:].det()
        assert det
        # Direct elimination on the complementary minor. Unit columns give no fill.
        minor=constraint.extract([i for i in range(n) if i not in omit_rows],
                                 [j for j in range(n) if j not in omit_cols])
        direct=minor.to_DM().det()
        assert sp.Rational(str(direct))==det
        kernel=sp.Matrix.hstack(*(sp.Matrix(v) for v in conserved[order_s]['kernel'])) if conserved[order_s]['kernel'] else sp.zeros(k,0)
        rec=dict(raw_ids=[[list(f),j] for f,j in raw],normal_basis=basis,
             matrix_orientation='rows, columns, exact value as rational string; index base 0',
             restrict=rows(restrict),lift=rows(lift),constraint=rows(constraint),
             normal_to_conserved=rows(kernel),raw_conserved=rows(lift*kernel),
             constraint_shape=[n,n],kernel_shape=[n,k],final_kernel_shape=[n,kernel.cols],
             minor_delete_rows=omit_rows,minor_delete_cols=omit_cols,minor_order=n-k,
             minor_determinant=str(det),direct_determinant=str(direct))
        with (out/f'order{order}.json').open('x') as handle:
            json.dump(rec,handle,separators=(',',':'))
        ranks[order]=dict(raw=n,covariance_rank=n-k,covariant=k,divergence_rank=k-kernel.cols,
                          final=kernel.cols,minor=str(det),constraint_nonzeros=len(rec['constraint']))
    data=dict(n=dim,orders=ranks,seconds=time.perf_counter()-t,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    (out/'receipt.json').write_text(json.dumps(data,indent=2))
    print(data,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('dimension',type=int)
    p.add_argument('base',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--history',type=Path,default=Path(__file__).resolve().parents[1] / 'inputs/metric')
    a=p.parse_args()
    main(a.dimension,a.base,a.output,a.history)
