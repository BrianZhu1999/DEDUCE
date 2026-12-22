"""Enumerate and certify the restrictions of all contractions to geodesic normal jets."""
import argparse
import gzip
import hashlib
import itertools
import json
import math
import platform
import resource
import sys
import time
from collections import Counter
from pathlib import Path

import sympy as sp

def compact(x):
    return json.dumps(x, ensure_ascii=False, separators=(',', ':')).encode()


def slot(i, j, k, l):
    return tuple(sorted((i,j))+sorted((k,l)))


def normal_parameters(d):
    axes=range(d)
    pairs=list(itertools.combinations_with_replacement(axes, 2))
    slots=[a+b for a in pairs for b in pairs]
    indices={p:i for i,p in enumerate(slots)}
    # Radial gauge g_ij(x)x^j = eta_ij x^j gives the independent linear equations.
    equations=[]
    for i in axes:
        for j,k,l in itertools.combinations_with_replacement(axes,3):
            row=Counter(indices[slot(i,t,*remaining)] for t,remaining in
                        ((j,(k,l)), (k,(j,l)), (l,(j,k))))
            equations.append(row)
    matrix=sp.SparseMatrix(len(equations),len(slots),
            {(r,k):v for r,e in enumerate(equations) for k,v in e.items()})
    echelon,pivot=matrix.rref()
    free=[j for j in range(len(slots)) if j not in pivot]
    coeffs=[None]*len(slots)
    for i,j in enumerate(free):
        coeffs[j]={i:sp.S.One}
    for r,j in enumerate(pivot):
        coeffs[j]={i:-echelon[r,k] for i,k in enumerate(free) if echelon[r,k]}
    denominator=math.lcm(*(int(v.q) for row in coeffs for v in row.values()))
    encoded=[[(k,int(v*denominator)) for k,v in row.items()] for row in coeffs]
    for row in equations:
        test=Counter()
        for j,w in row.items():
            for k,v in encoded[j]:
                test[k]+=w*v
        assert not any(test.values())
    data=dict(ordered_slots=slots,free_slots=[slots[j] for j in free],
              rows_per_slot=encoded,denominator=denominator,gauge_rank=len(pivot))
    lookup={abcd:encoded[indices[slot(*abcd)]] for abcd in itertools.product(axes,repeat=4)}
    return data,lookup


def matching_patterns(k, history):
    if k==0:
        return [('@',1)]
    n=4*k
    perms=[]
    for factors in itertools.permutations(range(k)):
        for internal in itertools.product(list(history.group('D2')), repeat=k):
            perm=tuple(4*factors[i]+j for i,p in enumerate(internal) for j in p)
            for external in ((n,n+1),(n+1,n)):
                perms.append(perm+external)
    remaining=set(history.pairings(tuple(range(n+2))))
    patterns=[]
    while remaining:
        first=min(remaining)
        orbit={history.recanonicalize(first,p) for p in perms}
        assert orbit <= remaining
        remaining-=orbit
        trace,free,pairs=min(history.decode(m,n) for m in orbit)
        letters=['']*n
        for label,i in zip('ab',free):
            letters[i]=label
        for label,(i,j) in zip('cdefgh',pairs):
            letters[i]=letters[j]=label
        expr=('@' if trace else '')+','.join(''.join(letters[i:i+4]) for i in range(0,n,4))
        patterns.append((expr,len(orbit)))
    return sorted(patterns)


def polynomial(d, pattern, lookup):
    """Integer coefficients before the shared output symmetrization/jet denominator."""
    sign=[-1]+[1]*(d-1)
    traced=pattern.startswith('@')
    jets=[tuple(ord(a)-97 for a in factor) for factor in pattern.lstrip('@').split(',') if factor]
    dummy_count=len(set(v for t in jets for v in t if v>=2))
    result=Counter()
    for i,j in itertools.combinations_with_replacement(range(d),2):
        if traced and i!=j:
            continue
        for dummy in itertools.product(range(d),repeat=dummy_count):
            factor=math.prod(sign[a] for a in dummy)*(sign[i] if traced else 1)
            for a,b in ((i,j),(j,i)):
                values=(a,b)+dummy
                components=[lookup[tuple(values[index] for index in term)] for term in jets]
                for factors in itertools.product(*components):
                    variables=tuple(sorted(axis for axis,weight in factors))
                    result[(i,j)+variables]+=factor*math.prod(weight for axis,weight in factors)
    return {t:v for t,v in result.items() if v}


def certify(candidates, denominator):
    keys=sorted(set().union(*(c.keys() for c in candidates)))
    rows=[[c.get(k,0) for c in candidates] for k in keys]
    row_pivots=[]; reduced={}
    prime=65537
    for i,original in enumerate(rows):
        row=[v%prime for v in original]
        for j in sorted(reduced):
            factor=row[j]
            if factor:
                row=[(v-factor*w)%prime for v,w in zip(row,reduced[j])]
        if any(row):
            j=next(k for k,v in enumerate(row) if v)
            scale=pow(row[j],-1,prime)
            reduced[j]=[(v*scale)%prime for v in row]
            row_pivots.append(i)
    submatrix=sp.Matrix([rows[i] for i in row_pivots])
    basis=list(submatrix.rref()[1])
    minor=submatrix[:,basis]
    determinant=minor.det()
    assert determinant and len(basis)==len(row_pivots)
    coordinates=minor.inv()*submatrix
    den=math.lcm(*(int(w.q) for w in coordinates))
    integer_weights=[[int(coordinates[i,j]*den) for i in range(len(basis))]
                     for j in range(coordinates.cols)]
    # Upper bound: verify the complete component polynomial, not test values.
    for row in rows:
        basis_row=[row[i] for i in basis]
        for j,weights in enumerate(integer_weights):
            assert sum(a*b for a,b in zip(basis_row,weights))==den*row[j]
    mapping=[[str(coordinates[i,j]) for i in range(len(basis))] for j in range(coordinates.cols)]
    relations=[]
    for i in range(coordinates.cols):
        if i not in basis:
            v={i:'1'}
            v.update({j:str(-coordinates[s,i]) for s,j in enumerate(basis) if coordinates[s,i]})
            relations.append(v)
    key_id={t:i for i,t in enumerate(keys)}
    sparse=[sorted((key_id[t],v) for t,v in c.items()) for c in candidates]
    cert=dict(basis_indices=basis,pivot_rows=row_pivots,minor_matrix=minor.tolist(),
              minor_determinant=str(determinant),minor_denominator_per_column=denominator,
              column_coordinates=mapping,kernel_relations=relations,
              certified_monomial_rows=len(keys))
    cert['minor_matrix']=[[int(v) for v in row] for row in cert['minor_matrix']]
    return cert,keys,sparse


def main(args):
    start=time.perf_counter()
    sys.path.insert(0,str(args.history))
    import generate as history
    assert Path(history.__file__).resolve()==(args.history/'generate.py').resolve()
    args.output.mkdir(exist_ok=False)
    variables,lookup=normal_parameters(args.dimension)
    (args.output/'normal_variables.json').write_bytes(compact(variables))
    groups={}; polynomial_groups={}; timing={}
    for k in range(3):
        then=time.perf_counter()
        patterns=matching_patterns(k,history)
        raw=sum(size for _,size in patterns)
        # Pilot covers the orbit inventory and an actual prefix of quartic contractions.
        listed=patterns[:min(4,len(patterns))] if args.pilot and k==2 else patterns
        names=[p for p,size in listed]
        columns=[polynomial(args.dimension,name,lookup) for name in names]
        denominator=2*variables['denominator']**k
        cert,rows,encoded=certify(columns,denominator)
        groups[str(2*k)]=dict(raw_matchings=raw,orbits=len(patterns),patterns=names,
            orbit_sizes=dict(patterns),basis=[names[i] for i in cert['basis_indices']],**cert)
        polynomial_groups[str(2*k)]=dict(rows=rows,denominator=denominator,
                                         coeffs_by_pattern=dict(zip(names,encoded)))
        timing[str(2*k)]=time.perf_counter()-then
    (args.output/'basis.json').write_bytes(compact(dict(dimension=args.dimension,groups=groups)))
    (args.output/'polynomials.json.gz').write_bytes(gzip.compress(compact(dict(groups=polynomial_groups)),mtime=0))
    report=dict(dimension=args.dimension,pilot=args.pilot,normal_dimension=len(variables['free_slots']),
                rank_by_order={k:len(v['basis']) for k,v in groups.items()},time_by_order=timing,
                raw_orbit_counts={k:[v['raw_matchings'],v['orbits']] for k,v in groups.items()},
                wall_s=time.perf_counter()-start,peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                history_sha256=hashlib.sha256(Path(history.__file__).read_bytes()).hexdigest(),
                source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),sympy=sp.__version__)
    (args.output/'receipt.json').write_bytes(compact(report))
    print(json.dumps(report))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('dimension',type=int,choices=(4,5))
    parser.add_argument('history',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--pilot',action='store_true')
    main(parser.parse_args())
