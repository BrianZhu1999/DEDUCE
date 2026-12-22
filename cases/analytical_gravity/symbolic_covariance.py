"""Polynomial Lie derivatives for the full quadratic/cubic coordinate freedom at unit Jacobian."""
import argparse
import gzip
import hashlib
import json
import math
import platform
import resource
import time
from collections import Counter
from fractions import Fraction as Q
from functools import lru_cache
from itertools import combinations_with_replacement
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


D=range(4)
ETA=(-1,1,1,1)


def key(kind,idx):
    return (kind,tuple(sorted(idx[:2]))+tuple(sorted(idx[2:])))


def at_frame(lib,vector):
    atoms=[key(a['kind'],a['idx']) for a in lib['atoms']]
    monomials=[]
    for monomial in lib['monomials']:
        scalar=1
        variables=[]
        for a in monomial:
            kind,idx=atoms[a]
            if kind in ('g','gi'):
                scalar*=ETA[idx[0]]*int(idx[0]==idx[1])
            else:
                variables.append(atoms[a])
        monomials.append((scalar,tuple(sorted(variables))))
    result=[Counter() for _ in range(10)]
    for col,coef in vector:
        for row,mon,num,den in lib['columns'][col]:
            scalar,keys=monomials[mon]
            if scalar:
                result[row][keys]+=Q(coef)*scalar*Q(num,den)
    return [{k:v for k,v in row.items() if v} for row in result]


def variation_factory(a,slots):
    def hit(*indices):
        return slots==tuple(sorted(indices))
    @lru_cache(None)
    def variation(atom):
        kind,idx=atom
        co=Counter()
        if kind=='dg' and len(slots)==2:
            b,c,i=idx
            co[()]=ETA[a]*(int(a==c and hit(b,i))+int(a==b and hit(c,i)))
        elif kind=='ddg':
            b,c,i,j=idx
            if len(slots)==3:
                co[()]=ETA[a]*(int(a==c and hit(b,i,j))+int(a==b and hit(c,i,j)))
            else:
                for check,fields in [((b,i),(a,c,j)),((c,i),(a,b,j)),
                                     ((b,j),(a,c,i)),((c,j),(a,b,i)),((i,j),(b,c,a))]:
                    if hit(*check):
                        co[(key('dg',fields),)]+=1
        return [(m,v) for m,v in co.items() if v]
    return variation


def verify(rows,a,slots):
    delta=variation_factory(a,slots)
    terms=0
    for row in rows:
        residual=Counter()
        for mon,coef in row.items():
            for j,atom in enumerate(mon):
                for change,factor in delta(atom):
                    dest=tuple(sorted(mon[:j]+mon[j+1:]+change))
                    residual[dest]+=coef*factor
                    terms+=1
        assert not any(residual.values()), (a,slots,[(k,v) for k,v in residual.items() if v][:3])
    return terms


def main(archive,cov,out):
    start=time.perf_counter()
    out.mkdir(exist_ok=False)
    polynomial=archive/'spatial/formal/poly_terms.json.gz'
    with gzip.open(polynomial,'rt') as f:
        table=json.load(f)
    frozen=json.loads(cov.read_bytes())
    summary=[]
    for vector in frozen['basis731']:
        rows=at_frame(table,vector)
        entries=[]
        for degree in (2,3):
            for a in D:
                for slots in combinations_with_replacement(D,degree):
                    terms=verify(rows,a,slots)
                    entries.append({'output':a,'derivative_slots':slots,'raw_contributions':terms,'uncancelled':0})
        summary.append({'component_polynomial_sizes':[len(r) for r in rows],'jet_generators':entries})
    rec={'sha256_basis':sha(cov),'sha256_source':sha(Path(__file__)),'sha256_polynomials':sha(polynomial),
         'fixed_point_metric':'diag(-1,1,1,1); g and inverse evaluated only after restricting J=I',
         'variables':'all independent g first and second derivatives and all T; no field equation',
         'generator_convention':'symmetric derivatives of coordinate monomial, not polynomial coefficients',
         'checks':summary,'validity':'Invariance under the 120 infinitesimal generators holds on the entire metric-jet fiber. The group of third-order coordinate jets fixing the origin and having J=I is connected (polynomial coordinates H,U). GL covariance transports the proof to every Lorentz metric.',
         'elapsed_seconds':time.perf_counter()-start,'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    with (out/'nonlinear_symbolic.json').open('x') as f:
        json.dump(rec,f,separators=(',',':'))
    print('Exact coordinate-jet infinitesimal identities:',len(summary)*120*10)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--archive',default=Path(__file__).resolve().parent / 'inputs',type=Path)
    ap.add_argument('--covariant',required=True,type=Path)
    ap.add_argument('--out',required=True,type=Path)
    args=ap.parse_args()
    main(args.archive,args.covariant,args.out)
