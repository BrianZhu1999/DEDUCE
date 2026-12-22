"""Generate contraction orbits of degree <=4 and count finite-dimensional identities."""
import argparse
from collections import Counter
from functools import cache
import hashlib
import importlib.util
import itertools
import json
import math
from pathlib import Path
import platform
import resource
import time

FAMILIES = [(), (2,), (1,1), (2,2), (2,1,1), (1,1,1,1)]


def permutations_of_slots(family):
    offsets = list(itertools.accumulate((2+d for d in family), initial=0))
    blocks = [tuple(itertools.permutations(range(o,o+2))) for o in offsets[:-1]]
    derivs = [tuple(itertools.permutations(range(o+2, o+2+d))) for o,d in zip(offsets,family)]
    variants = [[a+b for a,b in itertools.product(x,y)] for x,y in zip(blocks,derivs)]
    for order in itertools.permutations(range(len(family))):
        if tuple(family[i] for i in order) != family:
            continue
        for selected in itertools.product(*variants):
            orig = tuple(itertools.chain.from_iterable(selected[i] for i in order))
            for ends in [(offsets[-1],offsets[-1]+1),(offsets[-1]+1,offsets[-1])]:
                yield orig + ends


def cycle_type(perm):
    seen = set()
    lengths = []
    for i in range(len(perm)):
        if i not in seen:
            j = i
            length = 0
            while j not in seen:
                seen.add(j)
                length += 1
                j = perm[j]
            lengths.append(length)
    return tuple(sorted(lengths, reverse=True))


def partitions(size, limit=None):
    if not size:
        yield ()
        return
    for x in range(min(size, limit or size),0,-1):
        for tail in partitions(size-x,x):
            yield (x,)+tail


@cache
def character(beta, cycles):
    # Murnaghan--Nakayama in beta numbers: a rim hook slides a bead left.
    if not cycles:
        return int(beta == tuple(reversed(range(len(beta)))))
    hook = cycles[0]
    total = 0
    for index, old in enumerate(beta):
        new = old-hook
        if new < 0 or new in beta:
            continue
        phase = (-1)**sum(new < b < old for b in beta)
        next_beta = tuple(sorted((*beta[:index],*beta[index+1:], new), reverse=True))
        total += phase*character(next_beta,cycles[1:])
    return total


def count_family(family, dimension):
    nslots = sum(d+2 for d in family)+2
    group = list(permutations_of_slots(family))
    cycles = Counter(cycle_type(p) for p in group)
    terms = {}
    for half in partitions(nslots//2):
        shape = tuple(2*x for x in half)
        beta = tuple(x+len(shape)-i-1 for i,x in enumerate(shape))
        count = sum(pop*character(beta,ct) for ct,pop in cycles.items())
        assert count >= 0 and count%len(group) == 0
        terms[','.join(map(str,shape))] = count//len(group)
    canonical = sum(terms.values())
    independent = sum(v for s,v in terms.items() if len(s.split(','))<=dimension)
    return group, dict(total_derivatives=sum(family), slots=nslots, family=family,
            raw_pairings=math.prod(range(1,nslots,2)), slot_symmetry_order=len(group),
            symmetry_orbits=canonical, independent=independent, dimension_identities=canonical-independent,
            even_partition_multiplicities=terms,
            subgroup_cycles={','.join(map(str,k)): v for k,v in sorted(cycles.items())})


def historical_module(src):
    spec=importlib.util.spec_from_file_location('phase1_frozen_generator',src/'generate.py')
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def id_for(edges):
    return bytes(itertools.chain.from_iterable(sorted(tuple(sorted(pair)) for pair in edges)))


def all_orbits(hist,family,group,expected,old_basis):
    nslots=sum(2+d for d in family)+2
    lookup={}
    reps=[]
    for edges in hist.pairings(tuple(range(nslots))):
        key=bytes(itertools.chain.from_iterable(edges))
        if key in lookup:
            continue
        images={id_for((p[x],p[y]) for x,y in edges) for p in group}
        assert key in images
        ix=len(reps)
        for image in images:
            assert image not in lookup
            lookup[image]=ix
        record=dict(id=ix,slot_pairs=edges,orbit_size=len(images))
        reps.append(record)
    assert len(lookup)==math.prod(range(1,nslots,2)) and len(reps)==expected
    for op in old_basis:
        edges=list(op['pairs'])
        if op['trace']:
            edges.append((nslots-2,nslots-1))
        else:
            edges.extend(zip(op['free'],(nslots-2,nslots-1)))
        reps[lookup[id_for(edges)]]['phase1_name']=op['id']
    if old_basis:
        assert len({r['phase1_name'] for r in reps})==len(reps)
    return reps,lookup


def dump(path,data):
    with path.open('x') as f:
        json.dump(data,f,indent=2)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('dimension',type=int)
    ap.add_argument('mode',choices=['preflight','generate'])
    ap.add_argument('output',type=Path)
    ap.add_argument('--history',type=Path, default=Path(__file__).resolve().parents[1] / 'inputs/metric')
    args=ap.parse_args()
    args.output.mkdir()
    start=time.perf_counter()
    results={}
    hist=historical_module(args.history)
    old=json.loads((args.history/'basis.json').read_text())['operators']
    for family in FAMILIES:
        first=time.perf_counter()
        group,counts=count_family(family,args.dimension)
        key='D'+''.join(map(str,family)) if family else 'g'
        if args.mode=='generate':
            frozen_name={(2,):'D2',(1,1):'D1D1'}.get(family)
            base=[op for op in old if op['family']==frozen_name]
            reps,lookup=all_orbits(hist,family,group,counts['symmetry_orbits'],base)
            dump(args.output/(key+'_orbits.json'),reps)
        results[key]=counts
        print(key,counts['raw_pairings'],counts['symmetry_orbits'],counts['independent'],time.perf_counter()-first,flush=True)
    dump(args.output/'counts.json',results)
    dump(args.output/'resources.json',dict(host=platform.node(),seconds=time.perf_counter()-start,
          maxrss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
          source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),mode=args.mode,
          frozen_sources={p:hashlib.sha256((args.history/p).read_bytes()).hexdigest()
                            for p in ['generate.py','basis.json']}))


if __name__=='__main__':
    main()
