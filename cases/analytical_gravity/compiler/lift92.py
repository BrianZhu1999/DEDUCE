"""Exact general-coordinate expansion of the fourth radial normal metric jet."""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction as F
from functools import cache
from itertools import chain, combinations, product
import json
import math
from pathlib import Path
import platform
import resource
import sys
import time

import sympy as sp

ARCHIVE=Path(__file__).resolve().parents[1]
PREVIOUS=ARCHIVE/'compiler'
sys.path.insert(0,str(PREVIOUS))
from syntax9 import all_orbits, historical_module, id_for, permutations_of_slots
from lift9 import orbit_id, rows

FAMILIES=((2,2),(2,1,1),(1,1,1,1),(4,),(3,1))


def read(path):
    return json.loads(path.read_bytes())


def slot(i,j,d):
    return tuple(sorted((i,j))+sorted(d))


def coordinate_jet(p, inputs):
    """Lowered (q+1)-jet of the identity-tangent coordinate correction."""
    q=len(inputs)-1
    result=Counter()
    for t,other in enumerate(inputs):
        result[slot(p,other,inputs[:t]+inputs[t+1:])]-=F(1,q)
    all_slots=(p,)+inputs
    for i,j in combinations(range(q+2),2):
        rest=tuple(x for k,x in enumerate(all_slots) if k not in (i,j))
        result[slot(all_slots[i],all_slots[j],rest)]+=F(1,q*(q+1))
    return tuple((a,w) for a,w in result.items() if w)


def partitions(j,q):
    if not j:
        yield ()
    else:
        for n in (0,q):
            for extras in combinations(j[1:],n):
                block=(j[0],)+extras
                rest=tuple(x for x in j if x not in block)
                for tail in partitions(rest,q):
                    yield (block,)+tail


@cache
def chain_terms(factor,q,pos):
    # Differentiate J^a_i J^b_j g_ab(x). Allocate labeled derivatives to the
    # two Jacobians first, then partition the remaining derivatives by chain rule.
    i,j,*deriv=factor
    indices=tuple(range(len(deriv)))
    result=Counter()
    names=[f'z{pos}_{k}' for k in range(2+len(indices))]
    for nleft in (0,q):
        for left in combinations(indices,nleft):
            rem=tuple(k for k in indices if k not in left)
            for nright in (0,q):
                for right in combinations(rem,nright):
                    rest=tuple(k for k in rem if k not in right)
                    for groups in partitions(rest,q):
                        ki,kj=i,j
                        replacements=[]
                        if left:
                            ki=names[0]
                            replacements.append(coordinate_jet(ki,(i,)+tuple(deriv[k] for k in left)))
                        if right:
                            kj=names[1]
                            replacements.append(coordinate_jet(kj,(j,)+tuple(deriv[k] for k in right)))
                        metric_derivatives=[]
                        for g in groups:
                            if len(g)==1:
                                metric_derivatives.append(deriv[g[0]])
                            else:
                                a=names[2+g[0]]
                                metric_derivatives.append(a)
                                replacements.append(coordinate_jet(a,tuple(deriv[k] for k in g)))
                        metric=slot(ki,kj,metric_derivatives)
                        for bundle in product(*replacements):
                            factors=tuple(sorted((metric,*(k for k,w in bundle))))
                            result[factors]+=math.prod(w for k,w in bundle)
    return [(a,w) for a,w in result.items() if w]


def contract_metric(factors):
    jets=list(f for f in factors if len(f)>2)
    zero=[f for f in factors if len(f)==2]
    multiplier=1
    while zero:
        x,y=zero.pop()
        if x==y:
            multiplier*=4
            continue
        if x in ('a','b') and y in ('a','b'):
            # External metric times a scalar; orbit_id encodes this output.
            continue
        if y in ('a','b'):
            x,y=y,x
        jets=[tuple(x if k==y else k for k in f) for f in jets]
        zero=[tuple(x if k==y else k for k in f) for f in zero]
    return jets,multiplier


def label_rep(family,edges):
    n=sum(2+x for x in family)
    labels=['']*n
    for number,(a,b) in enumerate(edges):
        if b<n:
            labels[a]=labels[b]=f'k{number}'
        elif a<n:
            labels[a]='ab'[b-n]
    ret=[]
    for degree in family:
        ret.append(tuple(labels[:2+degree]))
        labels=labels[2+degree:]
    return ret


def stage(raw,q,look,reps):
    ans=Counter()
    for (f,idx), coeff in raw.items():
        factors=label_rep(f,reps[f][idx]['slot_pairs'])
        for bundle in product(*(chain_terms(t,q,j) for j,t in enumerate(factors))):
            jets,mult=contract_metric(list(chain.from_iterable(a for a,w in bundle)))
            key=orbit_id(jets,look)
            ans[key]+=coeff*mult*math.prod(w for a,w in bundle)
    return {k:v for k,v in ans.items() if v}


def load_library(base,previous):
    hist=historical_module(ARCHIVE/'inputs/metric')
    reps,lookup,certs={},{},{}
    for f in FAMILIES:
        name='D'+''.join(map(str,f))
        new=f in ((4,),(3,1))
        parent=base if new else previous
        syntax='syntax_extra' if new else 'syntax4'
        certs[f]=read(parent/(syntax+'_cert')/(name+'_basis.json'))
        reps[f]=read(parent/syntax/(name+'_orbits.json'))
        generated,lookup[f]=all_orbits(hist,f, list(permutations_of_slots(f)),len(reps[f]),[])
        assert all(tuple(map(tuple,a['slot_pairs']))==b['slot_pairs'] for a,b in zip(reps[f],generated))
    return reps,lookup,certs


def compile_column(pattern,lookup,reps):
    factors=[tuple(pattern.lstrip('@'))]
    current={orbit_id(factors,lookup):F(1)}
    for q in (4,2,1):
        # The intervening q=3 correction changes V only through first metric jets,
        # which are exactly zero after q=1 normalization (and stay zero for q>=2).
        current=stage(current,q,lookup,reps)
    return current


def emit(base,out,previous,pilot):
    start=time.perf_counter()
    out.mkdir()
    reps,lookup,certs=load_library(base,previous)
    vdata=read(base/'normal_extra/basis.json')
    old=read(previous/'lift4/order4.json')
    raw=[(f,j) for f in FAMILIES for j in certs[f]['pivots']]
    loc={item:i for i,item in enumerate(raw)}
    assert raw[:len(old['raw_ids'])]==[(tuple(f),i) for f,i in old['raw_ids']]
    old_names=old['normal_basis']
    names=old_names+vdata['basis']
    n,k=len(raw),len(names)
    lift=sp.MutableSparseMatrix(n,k,{})
    restrict=sp.MutableSparseMatrix(k,n,{})
    for a,b,v in old['lift']: lift[a,b]=sp.Rational(v)
    for a,b,v in old['restrict']: restrict[a,b]=sp.Rational(v)
    t0=time.perf_counter()
    for pat,col in zip(vdata['patterns'],vdata['column_coordinates']):
        key=orbit_id([tuple(pat.lstrip('@'))],lookup)
        if key in loc:
            for j,x in enumerate(col):
                restrict[len(old_names)+j,loc[key]]=sp.Rational(x)
    column_counts=[]
    for i,p in enumerate(vdata['basis'][:1] if pilot else vdata['basis']):
        col=i+len(old_names)
        coeffs=compile_column(p,lookup,reps)
        used=Counter()
        for (family,j),weight in coeffs.items():
            for ix,num,den in certs[family]['reduce'][j]:
                used[loc[(family,ix)]]+=weight*F(num,den)
        for row,weight in used.items():
            if weight: lift[row,col]=sp.Rational(weight)
        assert restrict*lift[:,col]==sp.eye(k)[:,col]
        column_counts.append([p,len(coeffs),sum(bool(x) for x in used.values())])
    tlift=time.perf_counter()-t0
    if not pilot:
        assert restrict*lift==sp.eye(k)
        t1=time.perf_counter()
        constraint=sp.SparseMatrix.eye(n)-lift*restrict
        assert constraint*lift==sp.zeros(n,k)
        omit_rows=list(restrict.rref()[1])
        omit_cols=list(lift.T.rref()[1])
        sign=(-1)**(sum(omit_rows)+sum(omit_cols))
        det=sign*restrict[:,omit_rows].det()*lift[omit_cols,:].det()
        assert det
        # All but the pure V and QQ columns of I-LR are unit columns. Strip those
        # rows/columns identically before exact elimination of the same large minor.
        rr=[i for i in range(n) if i not in omit_rows]
        cc=[j for j in range(n) if j not in omit_cols]
        free_cols=[j for j in cc if raw[j][0] not in ((4,),(2,2))]
        remove=set(free_cols).intersection(rr)
        rids=[i for i in rr if i not in remove]
        cids=[j for j in cc if j not in remove]
        cofactor=(-1)**sum(rr.index(i)+cc.index(i) for i in remove)
        actual=cofactor*constraint.extract(rids,cids).to_DM().det()
        assert sp.Rational(str(actual))==det
        record=dict(raw_ids=[[list(f),j] for f,j in raw],normal_basis=names,
                    restrict=rows(restrict),lift=rows(lift),constraint=rows(constraint),
                    constraint_shape=[n,n],kernel_shape=[n,k],minor_order=n-k,
                    minor_delete_rows=omit_rows,minor_delete_cols=omit_cols,
                    minor_determinant=str(det),direct_determinant=str(actual))
        (out/'order4.json').write_text(json.dumps(record,separators=(',',':')))
        for degree in (0,2):
            (out/f'order{degree}.json').write_bytes((previous/f'lift4/order{degree}.json').read_bytes())
        constraint_seconds=time.perf_counter()-t1
    else: constraint_seconds=0
    stats=dict(general_columns=n,normal_columns=k,new_column_counts=column_counts,
               raw_lift_seconds=tlift,constraint_seconds=constraint_seconds,
               elapsed_s=time.perf_counter()-start,peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    (out/'receipt.json').write_text(json.dumps(stats,indent=2))
    print(stats)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('base',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--previous',type=Path,default=Path.cwd())
    parser.add_argument('--pilot',action='store_true')
    a=parser.parse_args()
    emit(a.base,a.output,a.previous,a.pilot)
