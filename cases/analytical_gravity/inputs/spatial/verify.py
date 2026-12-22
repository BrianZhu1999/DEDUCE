"""Independent exact checks of the space-rotation library and of the 24 original columns."""
import argparse
import gzip
import hashlib
import itertools
import json
import math
import platform
from collections import Counter, defaultdict
from fractions import Fraction as Q
from functools import lru_cache
from pathlib import Path
from random import Random

import numpy as np
import sympy as sp

from frozen.jet_numeric import ROWS, evaluate, general_jet


ROOT = Path(__file__).resolve().parent
ROW_ID = {item:k for k,item in enumerate(ROWS)}


def atom_key(kind, slots):
    # g_ab, T_ab and their metric derivatives are symmetric in the metric slots.
    return (kind, tuple(sorted(slots[:2]))+tuple(sorted(slots[2:])))


def poly_rows(raw):
    cols=[]
    for col in raw['columns']:
        rows=[{} for _ in ROWS]
        for r,m,n,d in col:
            if m in rows[r] or n==0 or d<=0:
                raise ValueError(('noncanonical polynomial',r,m,n,d))
            rows[r][m]=Q(n,d)
        cols.append(rows)
    return cols


def check_so3_polynomials(raw,cols):
    """Lie derivatives of exact polynomials on each of the three coordinate planes."""
    original_atoms=[atom_key(a['kind'],a['idx']) for a in raw['atoms']]
    aids={a:i for i,a in enumerate(original_atoms)}
    original_mons=[tuple(sorted(v)) for v in raw['monomials']]
    mids={v:i for i,v in enumerate(original_mons)}
    if len(mids)!=len(original_mons) or len(aids)!=len(original_atoms):
        raise ValueError("Repeated scalar symbol or monomial.")
    results=[]
    for p,q in itertools.combinations((1,2,3),2):
        deriv=[]
        for kind,idx in original_atoms:
            new=Counter()
            for k,v in enumerate(idx):
                if v in (p,q):
                    w,sign=(q,-1) if v==p else (p,1)
                    other=atom_key(kind,idx[:k]+(w,)+idx[k+1:])
                    new[aids.setdefault(other,len(aids))]+=sign
            deriv.append([(j,t) for j,t in new.items() if t])
        @lru_cache(None)
        def dmon(m):
            atoms=original_mons[m]; out=Counter()
            for k,i in enumerate(atoms):
                for j,w in deriv[i]:
                    other=tuple(sorted(atoms[:k]+(j,)+atoms[k+1:]))
                    out[mids.setdefault(other,len(mids))]+=w
            return tuple((k,v) for k,v in out.items() if v)
        for c,polys in enumerate(cols):
            den=math.lcm(*(v.denominator for row in polys for v in row.values()))
            ipolys=[{k:v.numerator*(den//v.denominator) for k,v in row.items()} for row in polys]
            for ri,(i,j) in enumerate(ROWS):
                res=defaultdict(int)
                for m,v in ipolys[ri].items():
                    for k,t in dmon(m):
                        res[k]+=t*v
                for first,last in ((i,j),(j,i)):
                    if first in (p,q):
                        asc,sign=(q,-1) if first==p else (p,1)
                        out_row=ROW_ID[tuple(sorted((asc,last)))]
                        for k,v in ipolys[out_row].items():res[k]-=sign*v
                if any(res.values()):
                    raise ArithmeticError(('rotation Lie derivative',c,ri,p,q,
                                            next((a,b) for a,b in res.items() if b)))
        dmon.cache_clear()
        results.append(dict(plane=[p,q],rows_per_column=10,columns=len(cols),nonzero_residual_terms=0))
    return results


def original_polynomials(op,aids,mids):
    """Full four-valued index sums with the phase-I slot convention, without time-space splitting."""
    rows=[defaultdict(Q) for _ in ROWS]
    def record(pos, factors, value):
        signatures=[aids[atom_key(kind,idx)] for kind,idx in factors]
        mon=tuple(sorted(signatures))
        rows[ROW_ID[pos]][mids[mon]]+=value
    family=op['family']
    if family in ('g','T'):
        for pos in ROWS:
            record(pos,[(family,pos)],1)
        return rows
    if family=='gTrT':
        for idx in itertools.product(range(4),repeat=2):
            for pos in ROWS:record(pos,[('g',pos),('gi',idx),('T',idx)],1)
        return rows
    arity={'D2':4,'D1D1':6}[family]
    for idx in itertools.product(range(4),repeat=arity):
        factors=[('gi',(idx[a],idx[b])) for a,b in op['pairs']]
        factors+=[('ddg',idx)] if family=='D2' else [('dg',idx[:3]),('dg',idx[3:])]
        if op['trace']:
            for pos in ROWS: record(pos,factors+[('g',pos)],1)
        else:
            i,j=[idx[h] for h in op['free']]
            record(tuple(sorted((i,j))),factors,1 if i==j else Q(1,2))
    return rows


def check_embedding(ops,mapping,raw,cols):
    aids={atom_key(v['kind'],v['idx']):i for i,v in enumerate(raw['atoms'])}
    mids={tuple(sorted(m)):i for i,m in enumerate(raw['monomials'])}
    checks=[]
    for op,edges in zip(ops,mapping,strict=True):
        target=original_polynomials(op,aids,mids)
        replica=[defaultdict(Q) for row in ROWS]
        for col,n,d in edges:
            for k,row in enumerate(cols[col]):
                for mon,v in row.items():replica[k][mon]+=Q(n,d)*v
        for k in range(len(ROWS)):
            a={m:v for m,v in target[k].items() if v}
            b={m:v for m,v in replica[k].items() if v}
            if a!=b:
                raise ArithmeticError(('original reconstruction',op['id'],k,len(a),len(b)))
        checks.append(dict(id=op['id'],nonzero_monomials=sum(sum(bool(v) for v in row.values()) for row in target),residual_monomials=0))
    return checks


def pull(array,J):
    for k in range(array.ndim):
        array=np.moveaxis(np.tensordot(J.T,array,axes=([1],[k])),0,k)
    return array


def rotation(w,x,y,z):
    norm=w*w+x*x+y*y+z*z
    mat=np.array([[norm,0,0,0],[0,norm-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
        [0,2*(x*y+z*w),norm-2*(x*x+z*z),2*(y*z-x*w)],
        [0,2*(x*z-y*w),2*(y*z+x*w),norm-2*(x*x+y*y)]],dtype=object)
    J=mat*Q(1,norm)
    assert np.all(J.T@J==np.eye(4,dtype=int)) and sp.Matrix(J.tolist()).det()==1
    return J


def rational_seed(seed):
    g,dg,ddg,_=general_jet(seed)
    random=Random(seed+1903)
    t=np.zeros((4,4),dtype=object)
    for i,j in ROWS:
        t[i,j]=t[j,i]=Q(random.randrange(-11,12),random.randrange(1,8))
    return dict(g=g,dg=dg,ddg=ddg,T=t)


def numeric(cols,raw,sample):
    g=sp.Matrix(sample['g'].tolist())
    values=dict(**sample,gi=np.array(g.inv().tolist(),dtype=object))
    atoms=[Q(values[a['kind']][tuple(a['idx'])]) for a in raw['atoms']]
    mons=[math.prod(atoms[k] for k in m) for m in raw['monomials']]
    out=np.zeros((len(cols),4,4),dtype=object)
    for n,polys in enumerate(cols):
        for row,(i,j) in zip(polys,ROWS,strict=True):
            out[n,i,j]=out[n,j,i]=sum((v*mons[k] for k,v in row.items()),Q(0))
    return out


def check_original_numeric(basis,mapping,new,sample):
    g,dg,ddg,t=[sample[a] for a in ('g','dg','ddg','T')]
    native=evaluate(basis,g,dg,ddg)
    trace=sp.trace(sp.Matrix(g.tolist()).inv()*sp.Matrix(t.tolist()))
    expected=np.array(native.tolist(),dtype=object)
    expected=np.concatenate((expected,np.array([[g[i,j],t[i,j],trace*g[i,j]] for i,j in ROWS],dtype=object)),axis=1)
    extra=np.zeros_like(expected)
    for k,edges in enumerate(mapping):
        for col,n,d in edges:
            extra[:,k]+=np.array([new[col,i,j] for i,j in ROWS],dtype=object)*Q(n,d)
    assert np.all(extra==expected)
    return np.array([[[expected[ROW_ID[tuple(sorted((i,j)))],k] for j in range(4)] for i in range(4)]
                       for k in range(24)],dtype=object)


def json_matrix(mat):
    return [[str(v) for v in row] for row in mat]


def linear_trials(cols,raw,basis,embedding,names):
    boost=np.array([[Q(5,4),Q(3,4),0,0],[Q(3,4),Q(5,4),0,0],[0,0,1,0],[0,0,0,1]],dtype=object)
    shear=np.eye(4,dtype=object);shear[0,1]=Q(2,3);shear[2,0]=Q(-1,4)
    tests=(('R1',rotation(2,1,2,1),True),('R2',rotation(3,1,-1,2),True),('R3',rotation(1,2,-2,3),True),
           ('boost',boost,False),('shear',shear,False))
    eta=np.diag([-1,1,1,1])
    assert np.array_equal(boost.T@eta@boost,eta) and sp.Matrix(shear.tolist()).det()!=0
    records=[]
    for seed in (45019,45673):
        source=rational_seed(seed)
        baseline=numeric(cols,raw,source)
        originals=check_original_numeric(basis,embedding,baseline,source)
        for name,J,is_rotation in tests:
            transformed={k:pull(v,J) for k,v in source.items()}
            new=numeric(cols,raw,transformed)
            orig_new=check_original_numeric(basis,embedding,new,transformed)
            original_rhs=np.array([J.T@v@J for v in originals],dtype=object)
            assert np.all(orig_new==original_rhs)
            expected=np.array([J.T@v@J for v in baseline],dtype=object)
            discrepancy=new-expected
            witnesses={}
            ids=[]
            count=0
            for k,entry in enumerate(names):
                nonzero=[(i,j) for i,j in ROWS if discrepancy[k,i,j]]
                if nonzero:
                    ids.append(entry['id'])
                    count+=len(nonzero)
                    block=entry['block']
                    if block not in witnesses:
                        i,j=nonzero[0]
                        witnesses[block]=dict(id=entry['id'],component=[i,j],value_at_transformed_jet=str(new[k,i,j]),
                            transformed_old_value=str(expected[k,i,j]),difference=str(discrepancy[k,i,j]))
            assert (count==0) if is_rotation else (count>0)
            records.append(dict(seed=seed,map=name,old_from_new_J=json_matrix(J),split_columns=len(names),
                component_comparisons=10*len(names),noncovariant_columns=len(ids),nonzero_component_differences=count,
                failed_ids=ids,witnesses=witnesses,original_4d_reconstruction_mismatches=0,
                original_4d_covariance_mismatches=0))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    folder=args.output.resolve()
    out=folder/'verification.json'
    if out.exists(): raise FileExistsError(out)
    paths=[folder/'library.json',folder/'poly_terms.json.gz',folder/'embedding.json',ROOT/'frozen/basis.json']
    lib=json.loads(paths[0].read_bytes())
    with gzip.open(paths[1],'rt',encoding='utf-8') as f:raw=json.load(f)
    mapping=json.loads(paths[2].read_bytes())
    basis=json.loads(paths[3].read_bytes())['operators']
    ops=basis+[dict(id=f,family=f) for f in ('g','T','gTrT')]
    assert mapping['source_ids']==[v['id'] for v in ops]
    assert list(lib['row_order'])==[str(i)+str(j) for i,j in ROWS]
    names=lib['columns'];cols=poly_rows(raw)
    assert len(names)==len(cols)
    reports=dict(rotation_generators=check_so3_polynomials(raw,cols),
                 formal_original_24_reconstruction=check_embedding(ops,mapping['columns'],raw,cols),
                 finite_maps=linear_trials(cols,raw,basis,mapping['columns'],names))
    reports['input_sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths+[ROOT/'frozen/jet_numeric.py']}
    with out.open('x') as f:json.dump(reports,f,separators=(',',':'));f.write('\n')
    print(json.dumps({'columns':len(cols),'lie_generators':3,'original_columns':24,'sample_transforms':len(reports['finite_maps'])}))


if __name__=='__main__':
    main()
