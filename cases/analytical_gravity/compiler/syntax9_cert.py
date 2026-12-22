"""Certify a basis of the ordinary-coordinate contraction space by integer components."""
import argparse
import itertools
import math
import hashlib
import platform
import random
import resource
import time
from functools import cache
from pathlib import Path

import numpy as np
from syntax9 import FAMILIES, historical_module, count_family, all_orbits, id_for, dump

PRIME=1_000_000_007


def rational_lift(value):
    if value==0:
        return 0,1
    bound=math.isqrt(PRIME//2)
    r,s=PRIME,int(value)
    a,b=0,1
    while s>bound:
        q=r//s
        r,s=s,r-q*s
        a,b=b,a-q*b
    if b<0:
        s,b=-s,-b
    assert 0<b<=bound and math.gcd(s,b)==1
    return s,b


def certify(hist, family, dimension, basis_folder):
    import json
    start=time.perf_counter()
    group,count=count_family(family,dimension)
    reps,lookup=all_orbits(hist,family,group,count['symmetry_orbits'],[])
    nslots=count['slots']
    ncols=len(reps)
    orbit_scales=np.array([len(group)//r['orbit_size'] for r in reps],np.int64)
    rng=random.Random(16711+nslots)
    key='D'+''.join(map(str,family)) if family else 'g'
    saved=json.loads((basis_folder/(key+'_orbits.json')).read_text())
    assert all(v['id']==i and id_for(v['slot_pairs'])==id_for(reps[i]['slot_pairs']) for i,v in enumerate(saved))
    assert len(saved)==ncols

    @cache
    def within(slots):
        return list(hist.pairings(slots))

    piv={}
    pivot_order=[]
    trials=0
    determinant=1
    selected=[]
    colors=[]
    while len(piv)<count['independent']:
        trials+=1
        assert trials<120*max(1,ncols), (key,len(piv),trials)
        half=nslots//2
        k=min(half,dimension)
        # Balanced colour multiplicities give sparse component rows. Other
        # multiplicities are included for trace and disconnected contractions.
        occupancy=[1]*k
        for i in range(half-k):
            occupancy[rng.randrange(k)]+=1
        color=[i for i, size in enumerate(occupancy) for _ in range(2*size)]
        rng.shuffle(color)
        cells=[tuple(i for i,v in enumerate(color) if v==j) for j in range(k)]
        component=np.zeros(ncols,dtype=np.int64)
        for edgesets in itertools.product(*(within(c) for c in cells)):
            index=lookup[id_for(itertools.chain.from_iterable(edgesets))]
            component[index]+=1
        component*=orbit_scales
        vec=component.copy()
        for j in sorted(piv):
            if vec[j]:
                vec=(vec-vec[j]*piv[j])%PRIME
        nz=np.flatnonzero(vec)
        if not nz.size:
            continue
        j=int(nz[0])
        pivot=int(vec[j])
        determinant=determinant*pivot%PRIME
        piv[j]=(vec*pow(pivot,-1,PRIME))%PRIME
        pivot_order.append(j)
        selected.append(component)
        colors.append(color)
    ordered=sorted(piv)
    for i in reversed(ordered):
        for j in ordered:
            if j>=i:
                break
            if piv[j][i]:
                piv[j]=(piv[j]-piv[j][i]*piv[i])%PRIME
    reduce=[]
    for j in range(ncols):
        coeffs=[]
        for i in ordered:
            if piv[i][j]:
                num,den=rational_lift(piv[i][j])
                coeffs.append([i,num,den])
        reduce.append(coeffs)
    values=np.array(selected,dtype=object)
    for j,coeffs in enumerate(reduce):
        common=math.lcm(*(c[2] for c in coeffs))
        residue=common*values[:,j]-sum(values[:,i]*(num*(common//den)) for i,num,den in coeffs)
        assert all(x==0 for x in residue)
    return dict(family=family,dimension=dimension,pivots=ordered,reduce=reduce,colors=colors,
                minor_pivot_order=pivot_order,minor_det_mod_prime=determinant,prime=PRIME,
                component_row_factor=len(group),number_trials=trials,
                independent=count['independent'],orbit_count=ncols,wall_s=time.perf_counter()-start)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('dimension',type=int)
    ap.add_argument('basis_folder',type=Path)
    ap.add_argument('output',type=Path)
    ap.add_argument('--history',type=Path,default=Path(__file__).resolve().parents[1] / 'inputs/metric')
    args=ap.parse_args()
    start=time.perf_counter()
    args.output.mkdir()
    hist=historical_module(args.history)
    for fam in FAMILIES:
        key='D'+''.join(map(str,fam)) if fam else 'g'
        cert=certify(hist,fam,args.dimension,args.basis_folder)
        seconds=cert.pop('wall_s')
        dump(args.output/(key+'_basis.json'),cert)
        print(key,cert['independent'],cert['minor_det_mod_prime'],cert['number_trials'],seconds,flush=True)
    dump(args.output/'resources.json',dict(mode='certify',dimension=args.dimension,host=platform.node(),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        seconds=time.perf_counter()-start,maxrss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))


if __name__=='__main__':
    main()
