"""Compile formal divergence after differentiating the full general-coordinate contraction."""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction
from functools import lru_cache
from itertools import combinations_with_replacement, product
import gzip
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import platform
import resource
import time

import numpy as np
import opt_einsum as oe
import sympy as sp

AXES = range(4)
SIGN = (-1, 1, 1, 1)
HIST = Path.cwd()
ACTIVE = {(2,), (4,), (2,2), (3,1)}


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write(path, value):
    data=json.dumps(value, separators=(',',':')).encode()
    if path.suffix=='.gz':
        data=gzip.compress(data,mtime=0)
    with path.open('xb') as f:
        f.write(data)


def load(p):
    return json.loads(p.read_bytes())


SLOTS = {d: list(a+b for a in combinations_with_replacement(AXES,2)
                 for b in combinations_with_replacement(AXES,d)) for d in (2,3,5)}
ADDRESSES = {d:{a:i for i,a in enumerate(v)} for d,v in SLOTS.items()}


@lru_cache(maxsize=None)
def address(t):
    return ADDRESSES[len(t)-2][tuple(sorted(t[:2])+sorted(t[2:]))]


def raw_derivative(family,edges):
    """Integer column for twice the divergence, with both output orderings."""
    if family not in ACTIVE:
        return {}
    n=sum(d+2 for d in family)
    slots=[None]*(n+2)
    signed=[]
    for j,(a,b) in enumerate(edges):
        slots[a]=slots[b]=j
        if b<n or a>=n:
            signed.append(j)
    out=Counter()
    for vals in product(AXES,repeat=len(edges)):
        weight=math.prod(SIGN[vals[j]] for j in signed)
        v=[vals[j] for j in slots]
        args=[]
        pos=0
        for d in family:
            args.append(tuple(v[pos:pos+d+2]))
            pos+=d+2
        a,b=v[n:]
        for deriv,output in ((a,b),(b,a)):
            w=weight*SIGN[deriv]
            if len(args)==1:
                d=family[0]+1
                out[output,d,address(args[0]+(deriv,))]+=w
            elif family==(3,1):
                # Only the derivative of the first-order factor survives at P=0.
                out[output,2,address(args[1]+(deriv,)),3,address(args[0])]+=w
            else:
                for x,y in ((0,1),(1,0)):
                    out[output,2,address(args[x]),3,address(args[y]+(deriv,))]+=w
    return {k:v for k,v in out.items() if v}


def tensor(family,edges,fields):
    n=sum(d+2 for d in family)
    operands=[]
    sign=np.array(SIGN,dtype=np.int64)
    for i,j in edges:
        if j<n:
            operands.extend([np.diag(sign),[i,j]])
    loc=0
    for d in family:
        operands.extend([fields[d],list(range(loc,loc+2+d))])
        loc+=2+d
    if [n,n+1] in edges:
        val=oe.contract(*operands,[],optimize='greedy')
        return 2*np.diag(sign)*val
    free=[next(i for i,j in edges if j==b) for b in (n,n+1)]
    val=oe.contract(*operands,free,optimize='greedy')
    return val+val.T


def independent_probe(family,edges,col,arrays):
    # The surviving families are at most quadratic along each formal direction.
    # The exact centred two-point difference is their first derivative at zero.
    computed=np.zeros(4,dtype=np.int64)
    for a in AXES:
        plus={d:arrays[d]+arrays[d+1][...,a] for d in family}
        minus={d:arrays[d]-arrays[d+1][...,a] for d in family}
        diff=(tensor(family,edges,plus)-tensor(family,edges,minus))[a]
        assert np.all(diff%2==0)
        computed+=SIGN[a]*(diff//2)
    saved=[0]*4
    for k,weight in col.items():
        values=[int(arrays[d][SLOTS[d][i]]) for d,i in zip(k[1::2],k[2::2])]
        saved[k[0]]+=weight*math.prod(values)
    assert np.array_equal(computed,saved),(family,computed,saved)


def run(args):
    begin=time.perf_counter()
    args.output.mkdir()
    old=args.history
    hist_mod=Path(__file__).with_name('div9.py')
    spec=importlib.util.spec_from_file_location('frozen_div9',hist_mod)
    olddiv=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(olddiv)
    rng=np.random.default_rng(92017)
    random_fields={}
    for d in range(1,6):
        lookup={}
        a=np.zeros((4,)*(2+d),dtype=np.int64)
        for ix in np.ndindex(a.shape):
            key=tuple(sorted(ix[:2])+sorted(ix[2:]))
            if key not in lookup:
                lookup[key]=int(rng.integers(-2,3)) if d>1 else 0
            a[ix]=lookup[key]
        random_fields[d]=a
    # abs(input) <= 4 in the independent integer probes and each test has <=5 sums.
    assert 4**5 * 4**2 * 16 < 2**62
    tcompile=0.
    tsolve=0.
    inputs={str(hist_mod):digest(hist_mod)}
    if args.pilot:
        test={}
        for f in sorted(ACTIVE):
            n=sum(d+2 for d in f)
            edges=[list(p) for p in zip(range(0,n+2,2),range(1,n+2,2))]
            mixed=[edges[0][0],edges[-1][0]],[edges[0][1],edges[-1][1]]
            times=[]
            cols=[]
            for e in (edges,[*edges[1:-1],*mixed]):
                t=time.perf_counter()
                c=raw_derivative(f,e)
                times.append(time.perf_counter()-t)
                independent_probe(f,e,c,random_fields)
                cols.append(c)
            tcompile+=sum(times)
            t=time.perf_counter()
            cert,_=olddiv.certify(cols)
            tsolve+=time.perf_counter()-t
            test[str(f)]={'rows':cert['nonzero_rows'],'rank':cert['rank'],'minor':cert['determinant'],'raw_seconds':times}
        write(args.output/'examples.json',test)
    else:
        edges_cache={}
        probe_count=0
        results={}
        for degree in (0,2,4):
            p=(args.base/'lift'/f'order{degree}.json') if degree==4 else (old/'lift4'/f'order{degree}.json')
            inputs[str(p)]=digest(p)
            lift=load(p)
            t=time.perf_counter()
            cols=[Counter() for _ in lift['normal_basis']]
            amp=defaultdict(list)
            common=math.lcm(*(Fraction(w).denominator for i,j,w in lift['lift']))
            for i,j,w in lift['lift']:
                amp[i].append((j,int(common*Fraction(w))))
            for i,(family,index) in enumerate(lift['raw_ids']):
                f=tuple(family)
                if f not in ACTIVE or i not in amp:
                    continue
                if f not in edges_cache:
                    src=args.base/'syntax_extra' if f in ((4,),(3,1)) else old/'syntax4'
                    p=src/('D'+''.join(map(str,f))+'_orbits.json')
                    inputs[str(p)]=digest(p)
                    edges_cache[f]=load(p)
                edges=edges_cache[f][index]['slot_pairs']
                c=raw_derivative(f,edges)
                independent_probe(f,edges,c,random_fields)
                probe_count+=1
                for j,weight in amp[i]:
                    for k,v in c.items():
                        cols[j][k]+=weight*v
            cols=[{k:v for k,v in c.items() if v} for c in cols]
            tcompile+=time.perf_counter()-t
            t=time.perf_counter()
            cert,expanded=olddiv.certify(cols)
            tsolve+=time.perf_counter()-t
            cert.update(basis=lift['normal_basis'],common_denominator=2*common)
            results[degree]=cert
            write(args.output/f'constraints{degree}.json.gz',expanded)
            # Push the exact solutions back to the fixed raw basis and check their leading symbols.
            raw=[]
            for row,terms in sorted(amp.items()):
                for j,v in enumerate(cert['kernel']):
                    x=Fraction(sum(w*v[i] for i,w in terms),common)
                    if x:
                        raw.append([row,j,str(x)])
            pivot_v=[(i,j,w) for i,j,w in raw if lift['raw_ids'][i][0]==[4]]
            vmap=sp.MutableSparseMatrix(len(lift['raw_ids']),len(cert['kernel']),{})
            for i,j,w in pivot_v:
                vmap[i,j]=sp.Rational(w)
            cert.update(raw_conserved=raw,highest_fourth_jet_rank=vmap.rank())
        write(args.output/'slots.json',SLOTS)
        write(args.output/'kernel.json',results)
        write(args.output/'exact_derivative_probes.json',{'checked_raw_graphs':probe_count,'seed':92017,'max_residual':'0'})
    receipt={'host':platform.node(),'program_sha256':digest(Path(__file__)), 'inputs':inputs,
             'mode':'pilot' if args.pilot else 'formal','compile_s':tcompile,'elimination_s':tsolve,
             'wall_s':time.perf_counter()-begin,'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    write(args.output/'receipt.json',receipt)
    print(receipt)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('base',type=Path)
    ap.add_argument('output',type=Path)
    ap.add_argument('--history',type=Path,default=HIST)
    ap.add_argument('--pilot',action='store_true')
    run(ap.parse_args())
