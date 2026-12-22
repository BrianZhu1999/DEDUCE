"""Upper-rank witnesses from alternating one too many metric indices."""
import argparse
import hashlib
import itertools
import json
import platform
import random
import resource
import time
from pathlib import Path

import numpy as np
from syntax9 import FAMILIES, historical_module, count_family, all_orbits, id_for, dump
from syntax9_cert import PRIME


def antisym(family, dimension, hist, previous):
    key='D'+''.join(map(str,family)) if family else 'g'
    cert=json.loads((previous/(key+'_basis.json')).read_text())
    group,counts=count_family(family,dimension)
    reps,lookup=all_orbits(hist,family,group,counts['symmetry_orbits'],[])
    n=len(reps)
    k=dimension+1
    target=n-cert['independent']
    if target==0:
        return dict(identity_rank=0,rows=[],minor_cols=[],minor_det_mod_prime=1,trials=0)
    perms_sign=[(p,(-1)**sum(i>j for i,j in itertools.combinations(p,2))) for p in itertools.permutations(range(k))]
    rng=random.Random(82161+counts['slots'])
    piv={}
    rows=[]
    pivot_cols=[]
    det=1
    for trial in range(1,100000):
        labels=list(range(counts['slots']))
        rng.shuffle(labels)
        left,right=labels[:k],labels[k:2*k]
        others=list(zip(labels[2*k::2],labels[2*k+1::2]))
        row=np.zeros(n,dtype=np.int64)
        for p,sign in perms_sign:
            raw=id_for(itertools.chain(zip(left,(right[i] for i in p)),others))
            row[lookup[raw]]+=sign
        vec=row%PRIME
        for j in sorted(piv):
            if vec[j]:
                vec=(vec-vec[j]*piv[j])%PRIME
        nz=np.flatnonzero(vec)
        if not nz.size:
            continue
        j=int(nz[0])
        a=int(vec[j])
        det=det*a%PRIME
        piv[j]=(vec*pow(a,-1,PRIME))%PRIME
        pivot_cols.append(j)
        # Verify that the independent observed columns give zero for this formal identity.
        from fractions import Fraction
        check={}
        for i in np.flatnonzero(row):
            for col,num,den in cert['reduce'][i]:
                check[col]=check.get(col,Fraction(0))+int(row[i])*Fraction(num,den)
        assert not any(check.values())
        rows.append(dict(left=left,right=right,remaining=others,
                         canonical_relation=[[int(i),int(row[i])] for i in np.flatnonzero(row)]))
        if len(rows)==target:
            break
    assert len(rows)==target,(len(rows),target)
    return dict(identity_rank=target,rows=rows,minor_cols=pivot_cols,minor_det_mod_prime=det,trials=trial,prime=PRIME)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('dimension',type=int)
    p.add_argument('cert_dir',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--history',type=Path,default=Path(__file__).resolve().parents[1] / 'inputs/metric')
    a=p.parse_args()
    a.out.mkdir()
    start=time.perf_counter()
    hist=historical_module(a.history)
    results={}
    for f in FAMILIES:
        key='D'+''.join(map(str,f)) if f else 'g'
        record=antisym(f,a.dimension,hist,a.cert_dir)
        results[key]=record
        print(key,record['identity_rank'],record['trials'],record['minor_det_mod_prime'],flush=True)
    dump(a.out/'determinant_identities.json',results)
    dump(a.out/'resources.json',dict(seconds=time.perf_counter()-start,
          peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
          source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))


if __name__=='__main__':
    main()
