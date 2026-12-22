"""Enumerate contractions with the metric, inverse metric, and metric jets of total order two."""
from collections import Counter
from hashlib import sha256
from itertools import permutations
import json
import math
from pathlib import Path
import platform
import time


HERE = Path(__file__).resolve().parent


def pairings(slots):
    if not slots:
        yield ()
        return
    first, others = slots[0], slots[1:]
    for j, second in enumerate(others):
        for rest in pairings(others[:j]+others[j+1:]):
            yield ((first,second),)+rest


def group(family):
    if family == 'D2':
        for ab in permutations((0,1)):
            for cd in permutations((2,3)):
                yield ab+cd
    elif family == 'D1D1':
        for left,right in ((0,3),(3,0)):
            for ab in permutations((left,left+1)):
                for de in permutations((right,right+1)):
                    yield ab+(left+2,)+de+(right+2,)


def recanonicalize(pairs, index_map):
    return tuple(sorted(tuple(sorted((index_map[a],index_map[b]))) for a,b in pairs))


def decode(pairs,n):
    if (n,n+1) in pairs:
        return True,(),tuple(p for p in pairs if p[0]<n and p[1]<n)
    external={b:a for a,b in pairs if b>=n}
    return False,(external[n],external[n+1]),tuple(p for p in pairs if p[1]<n)


def expression(family, trace, free, pairs):
    n=4 if family=='D2' else 6
    labels=['']*n
    for idx,slot in enumerate(free):
        labels[slot]='ij'[idx]
    inverses=[]
    for k,(a,b) in enumerate(pairs):
        first,second='abcdef'[2*k:2*k+2]
        labels[a],labels[b]=first,second
        inverses.append('g^{'+first+second+'}')
    assert all(labels)
    def metric(indices):
        return 'g_{'+''.join(indices[:2])+','+''.join(indices[2:])+'}'
    jets=[metric(labels)] if family=='D2' else [metric(labels[:3]),metric(labels[3:])]
    inner=' '.join(inverses+jets)
    return ('g_{ij} '+inner) if trace else ('Sym_{ij}('+inner+')')


def generate(family,offset):
    n=4 if family=='D2' else 6
    perms=[p+q for p in group(family) for q in ((n,n+1),(n+1,n))]
    all_matches=set(pairings(tuple(range(n+2))))
    remaining=set(all_matches)
    orbit_records=[]
    while remaining:
        seed=min(remaining)
        orbit={recanonicalize(seed,p) for p in perms}
        assert orbit.issubset(remaining)
        remaining.difference_update(orbit)
        trace,free,pairs=min(decode(p,n) for p in orbit)
        orbit_records.append((trace,free,pairs,sorted(orbit)))
    operators=[]
    groups=[]
    for index,(trace,free,pairs,orbit) in enumerate(sorted(orbit_records),start=offset):
        name='O'+str(index).zfill(2)
        operators.append(dict(id=name,family=family,trace=trace,free=free,pairs=pairs,
                              expression=expression(family,trace,free,pairs)))
        groups.append(dict(id=name,trace=trace,ordered_raw_count=len(orbit),ordered_raw_matchings=orbit))
    # Burnside double-counts fixed matchings independently of orbit representatives.
    fixed_by_element=[]
    for p in perms:
        fixed_by_element.append(dict(permutation=p, fixed_free=sum(decode(m,n)[0] is False and recanonicalize(m,p)==m for m in all_matches),
                                     fixed_trace=sum(decode(m,n)[0] is True and recanonicalize(m,p)==m for m in all_matches)))
    for trace, field in ((False,'fixed_free'),(True,'fixed_trace')):
        assert sum(r[field] for r in fixed_by_element)==len(perms)*sum(r['trace']==trace for r in operators)
    raw_counts=Counter(decode(p,n)[0] for p in all_matches)
    counts={'raw_ordered_free':raw_counts[False],'raw_trace':raw_counts[True],
            'raw_after_only_output_swap':raw_counts[False]//2+raw_counts[True],
            'independent_free':sum(not r['trace'] for r in operators),
            'independent_trace':sum(r['trace'] for r in operators)}
    return operators,dict(slot_count=n,statistics=counts,symmetry_group_size=len(perms),burnside=fixed_by_element,orbits=groups)


def dump(path,data):
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
