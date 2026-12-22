"""Split frozen contractions by time/spatial dummy ranges and exact output projections."""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction
from functools import lru_cache
import gzip
import hashlib
from itertools import product,combinations_with_replacement
import json
from math import gcd
from pathlib import Path
import platform
import resource
from time import perf_counter

from inputs.metric import generate as old

HERE=Path(__file__).resolve().parent
ROWS=list(combinations_with_replacement(range(4),2))
RID={p:i for i,p in enumerate(ROWS)}
BLOCKS=('time','mixed','trace','stf')
RANGES={0:(0,),1:(1,2,3),2:(0,1,2,3)}
FAMILIES=('D2','D1D1','g','T','gTrT')


def dump(path,obj):
    raw=json.dumps(obj,ensure_ascii=False,separators=(',',':')).encode()
    if path.suffix=='.gz':
        raw=gzip.compress(raw,compresslevel=5,mtime=0)
    with path.open('xb') as f:
        f.write(raw)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def external(block,i,j,orientation):
    """Integer weights, all divided by six; spatial trace is embedded in the tensor."""
    if block=='time':
        return [(0,0,6)] if i==j==0 else []
    if block=='mixed':
        if i==0 and j!=0:
            return [(0,j,6)] if orientation=='0i' else [(j,0,6)]
        return []
    if block=='full':
        return [(i,j,3),(j,i,3)]
    if i==0:
        return []
    trace=[(a,a,2) for a in (1,2,3)] if i==j else []
    if block=='trace':
        return trace
    return [(i,j,3),(j,i,3)]+[(a,b,-c) for a,b,c in trace]


class Terms:
    def __init__(self):
        self.atoms={}
        self.monomials={}

    @lru_cache(None)
    def atom(self,kind,*slots):
        if kind=='ddg':
            slots=tuple(sorted(slots[:2])+sorted(slots[2:]))
        else:
            slots=tuple(sorted(slots[:2]))+slots[2:]
        return self.atoms.setdefault((kind,slots),len(self.atoms))

    def expand(self,d):
        family,free,pairs,colors=d['family'],d['free'],d['pairs'],d['colors']
        ranges=[RANGES[c] for edge in colors for c in edge]
        varying=[s for edge in pairs for s in edge]
        table=Counter()
        n={'D2':4,'D1D1':6,'gTrT':2}.get(family,0)
        slots=[0]*n
        inner=lambda vals:self.monomials.setdefault(tuple(sorted(vals)),len(self.monomials))
        for assignment in product(*ranges):
            for s,i in zip(varying,assignment):
                slots[s]=i
            inverse=[self.atom('gi',slots[a],slots[b]) for a,b in pairs]
            for row,(a,b) in enumerate(ROWS):
                for i,j,w in external(d['block'],a,b,d['orientation']):
                    if free:
                        slots[free[0]],slots[free[1]]=i,j
                    if family=='D2':
                        fields=[self.atom('ddg',*slots)]
                    elif family=='D1D1':
                        fields=[self.atom('dg',*slots[:3]),self.atom('dg',*slots[3:])]
                    elif family=='gTrT':
                        fields=[self.atom('T',*slots)]
                    else:
                        fields=[self.atom(family,i,j)]
                    if d['trace']:
                        fields.append(self.atom('g',i,j))
                    mon=inner(inverse+fields)
                    table[row,mon]+=w
        return {k:v for k,v in table.items() if v}


@lru_cache(None)
def permutations_for(family):
    if family in ('D2','D1D1'):
        return list(old.group(family))
    if family=='gTrT':
        return [(0,1),(1,0)]
    return [()]


def orbit_key(d):
    family=d['family']
    fixed=[]
    for p in permutations_for(family):
        pairs=[]
        for (a,b),(u,v) in zip(d['pairs'],d['colors']):
            one,two=(p[a],u),(p[b],v)
            pairs.append(tuple(sorted((one,two))))
        free=tuple(p[a] for a in d['free'])
        if d['orientation']=='i0':
            free=free[::-1]
        if d['block']!='mixed':
            free=tuple(sorted(free))
        fixed.append((free,tuple(sorted(pairs))))
    return family,d['trace'],d['block'],min(fixed)


def children(op):
    count=len(op['pairs'])
    for mask in product((0,1),repeat=2*count):
        colors=[list(mask[i:i+2]) for i in range(0,len(mask),2)]
        for block,axes in [('time',['same']),('mixed',['0i','i0']),('trace',['same']),('stf',['same'])]:
            for orientation in axes:
                yield dict(family=op['family'],trace=op['trace'],free=op['free'],pairs=op['pairs'],
                           colors=colors,block=block,orientation=orientation)


def primitive(vector):
    items=sorted(vector.items())
    divisor=0
    for _,value in items:
        divisor=gcd(divisor,abs(value))
    if items[0][1]<0:
        divisor=-divisor
    return tuple((r,m,w//divisor) for (r,m),w in items),divisor


def material(f):
    return dict(id=f,family=f,trace=(f=='gTrT'),free=[],pairs=[[0,1]] if f=='gTrT' else [])


def run(out,pilot):
    start=perf_counter()
    basis = {"operators": []}
    enum = {}
    for family in ("D2", "D1D1"):
        ops, enum[family] = old.generate(family, len(basis["operators"]) + 1)
        basis["operators"].extend(ops)
    selected=('D2',) if pilot else ('D2','D1D1')
    op_list=[o for o in basis['operators'] if o['family'] in selected]+[material(f) for f in FAMILIES[2:]]
    raw_sources=[]
    for family in selected:
        n=enum[family]['slot_count']
        all_matches=set()
        for orbit in enum[family]['orbits']:
            for match in orbit['ordered_raw_matchings']:
                pairs=tuple(tuple(p) for p in match)
                assert pairs not in all_matches
                all_matches.add(pairs)
                trace,free,internal=old.decode(pairs,n)
                raw_sources.append(dict(family=family,trace=trace,free=free,pairs=internal,matching=match,orbit=orbit['id']))
        assert all_matches==set(old.pairings(tuple(range(n+2))))
    raw_sources += [material(f) for f in FAMILIES[2:]]
    terms=Terms()
    orbits={}
    normalized={}
    columns=[]
    vectors=[]
    raw_alias=[]
    stats=defaultdict(Counter)
    def intern(d):
        key=orbit_key(d)
        if key in orbits:
            return orbits[key]
        v=terms.expand(d)
        stats[d['family']]['orbit_representatives']+=1
        if not v:
            result=(None,Fraction(0))
        else:
            canonical,scale=primitive(v)
            if canonical not in normalized:
                idx=len(columns)
                normalized[canonical]=(idx,scale)
                columns.append(dict(id=f'C{idx+1:05d}',block=d['block'],family=d['family'],representative=d,scale=[1,1]))
                vectors.append(v)
                stats[d['family']]['canonical']+=1
            idx,original_scale=normalized[canonical]
            result=(idx,Fraction(scale,original_scale))
        orbits[key]=result
        return result
    for src_i,op in enumerate(raw_sources):
        for d in children(op):
            idx,r=intern(d)
            stats[d['family']]['raw']+=1
            if idx is None:
                stats[d['family']]['zero']+=1
            raw_alias.append([src_i,d['colors'],d['block'],d['orientation'],idx,r.numerator,r.denominator])
    freeze_s=perf_counter()-start
    before=len(columns)
    embedding=[]
    checks=[]
    for op in op_list:
        flat=defaultdict(Fraction)
        for d in children(op):
            idx,r=intern(d)
            if idx is not None:
                flat[idx]+=r* (Fraction(1,2) if d['block']=='mixed' else 1)
        flat={i:w for i,w in flat.items() if w}
        expected=terms.expand(dict(**{k:op[k] for k in ('family','free','trace','pairs')},
                                   colors=[[2,2] for pair in op['pairs']],block='full',orientation='same'))
        mapped=defaultdict(Fraction)
        for i,w in flat.items():
            for key,num in vectors[i].items():
                mapped[key]+=num*w
        assert expected=={k:v for k,v in mapped.items() if v},op['id']
        embedding.append([[i,w.numerator,w.denominator] for i,w in sorted(flat.items())])
        checks.append(dict(source=op['id'],nonzero_mapped_columns=len(flat),monomials_with_row=len(expected),exact_residual_nnz=0))
    assert len(columns)==before
    out.mkdir(parents=True,exist_ok=True)
    dump(out/'library.json',dict(row_order=[f'{i}{j}' for i,j in ROWS],columns=columns))
    packed=[]
    for v in vectors:
        entries=[]
        for (row,mon),num in sorted(v.items()):
            q=Fraction(num,6)
            entries.append([row,mon,q.numerator,q.denominator])
        packed.append(entries)
    dump(out/'poly_terms.json.gz',dict(atoms=[dict(kind=k,idx=ix) for k,ix in terms.atoms],
                                    monomials=list(terms.monomials),columns=packed))
    dump(out/'aliases.json.gz',dict(raw_sources=raw_sources,records=raw_alias,
         fields=['source_index','colors','block','orientation','library_index_or_null','ratio_num','ratio_den']))
    dump(out/'embedding.json',dict(source_ids=[o['id'] for o in op_list],columns=embedding,checks=checks))
    by_block={b:dict(Counter(c['family'] for c in columns if c['block']==b)) for b in BLOCKS}
    report=dict(pilot=pilot,pairings=len(raw_sources)-3,raw=len(raw_alias),orbit_representatives=len(orbits),
                canonical=len(columns),atoms=len(terms.atoms),monomials=len(terms.monomials),nonzeros=sum(map(len,packed)),
                families={k:dict(v) for k,v in stats.items()},canonical_by_block=by_block,
                generation_s=freeze_s,elapsed_s=perf_counter()-start,peak_rss_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                inputs={p.name:digest(p) for p in [Path(__file__),HERE/'inputs/metric/generate.py']})
    dump(out/'generation.json',report)
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--pilot',action='store_true')
    args=parser.parse_args()
    run(args.output,args.pilot)
