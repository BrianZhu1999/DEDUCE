"""Compile every coefficient of the covariant divergence in a locally inertial frame.

A formal symbol (p,q;k,l,i) has the symmetries of Sym^2 V* tensor Sym^3 V*.
No field derivatives above order two are used as operator inputs.
"""
import argparse
import functools
import gzip
import hashlib
import itertools
import json
import math
import platform
import resource
import time
from collections import Counter, defaultdict
from pathlib import Path

import sympy as sp


def write(path, obj):
    data = json.dumps(obj, ensure_ascii=False, separators=(',', ':')).encode()
    if path.suffix == '.gz':
        data = gzip.compress(data, mtime=0)
    with path.open('xb') as stream:
        stream.write(data)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def slot(i, j, k, l):
    return tuple(sorted((i,j)) + sorted((k,l)))


@functools.lru_cache(None)
def project6(i, j, k, l):
    """Six times the cubic-coordinate normal representative P(B), as a linear map."""
    weights = Counter()
    for index, value in [
        ((i,j,k,l), 2), ((k,l,i,j), 2),
        ((i,k,j,l), -1), ((i,l,j,k), -1),
        ((j,k,i,l), -1), ((j,l,i,k), -1)
    ]:
        weights[slot(*index)] += value
    return {k:v for k,v in weights.items() if v}


def certify_projection(dim):
    """Verify radial gauge, pure coordinate annihilation, and P^2=P as coefficient identities."""
    pair = list(itertools.combinations_with_replacement(range(dim), 2))
    for (i,j),(k,l) in itertools.product(pair,repeat=2):
        projected = project6(i,j,k,l)
        repeated, gauge, radial = Counter(), Counter(), Counter()
        for (a,b,c,d),v in projected.items():
            for term,w in project6(a,b,c,d).items():
                repeated[term] += v*w
            for x,y in ((a,b),(b,a)):
                key = (x,*sorted((y,c,d)))
                gauge[key] += v
        for indices in ((i,j,k,l),(i,k,j,l),(i,l,j,k)):
            radial.update(project6(*indices))
        assert all(repeated[t] == 6*projected.get(t,0) for t in repeated.keys() | projected.keys())
        assert not any(gauge.values()) and not any(radial.values())
    return len(pair)**2


def coeff_rows(rows, entries, free_slots):
    # Div_b E = sum_a eta^aa d_a E_ab at the origin. The integer matrix is
    # scaled by 6 times the denominator of the component polynomial.
    result = defaultdict(int)
    for row_index, coeff in entries:
        i, j, *monomial = rows[row_index]
        outputs = [(i,j)] if i==j else [(i,j),(j,i)]
        for a,b in outputs:
            sign = -1 if a==0 else 1
            for k,v in enumerate(monomial):
                rem = tuple(monomial[:k]+monomial[k+1:])
                for (p,q,r,s),w in project6(*free_slots[v]).items():
                    key = (b, *rem, p,q, *sorted((r,s,a)))
                    result[key] += sign*coeff*w
    return {k:v for k,v in result.items() if v}


def integer_vector(vec):
    lcm = math.lcm(*(int(sp.denom(v)) for v in vec))
    integers = [int(v*lcm) for v in vec]
    divisor = math.gcd(*integers)
    integers = [v//divisor for v in integers]
    return integers if next(v for v in integers if v) > 0 else [-v for v in integers]


def certify(columns):
    width = len(columns)
    keys = sorted(set().union(*(c.keys() for c in columns)))
    rows = [[col.get(k,0) for col in columns] for k in keys]
    witnesses = []
    pivrows = sp.zeros(0,width)
    # Repeated rows are common; only tiny witness matrices enter rational elimination.
    seen = set()
    for i,row in enumerate(rows):
        key = tuple(row)
        if key in seen:
            continue
        seen.add(key)
        trial = pivrows.col_join(sp.Matrix([row]))
        if trial.rank() > len(witnesses):
            witnesses.append(i)
            pivrows = trial
            if len(witnesses)==width:
                break
    pivot_cols = list(pivrows.rref()[1])
    minor = pivrows[:,pivot_cols]
    determinant = int(minor.det())
    assert determinant != 0
    kernel = [integer_vector(v) for v in pivrows.nullspace()]
    assert len(kernel) + len(witnesses) == width
    assert all(not any(sum(a*b for a,b in zip(row,v)) for row in rows) for v in kernel)
    return {
        'nonzero_rows':len(rows), 'rank':len(witnesses), 'kernel':kernel,
        'independent_rows':witnesses, 'independent_row_labels':[keys[i] for i in witnesses],
        'pivot_columns':pivot_cols, 'minor':minor.tolist() if not pivot_cols else [[int(x) for x in row] for row in minor.tolist()],
        'determinant':determinant, 'all_kernel_coefficient_residuals_exactly_zero':True,
    }, {'keys':keys,'rows':rows}


def pilot(dim):
    # Generate ordinary two-jet slots first. The pilot chooses a trace by one
    # legal pairing and multiplies it by itself to exercise repeated-factor rules.
    points = range(dim)
    pairs = list(itertools.combinations_with_replacement(points,2))
    slots = [(*p,*q) for p,q in itertools.product(pairs, repeat=2)]
    loc = {s:i for i,s in enumerate(slots)}
    out = {}
    for degree in (1,2):
        polys = defaultdict(int)
        for a in points:
            for i in points:
                for k in points:
                    first = loc[(i,i,k,k)]
                    if degree == 1:
                        polys[a,a,first] += (-1)**((a==0)+(i==0)+(k==0))
                    else:
                        for j in points:
                            for l in points:
                                indices = sorted((first,loc[(j,j,l,l)]))
                                polys[a,a,*indices] += (-1)**((a==0)+(i==0)+(k==0)+(j==0)+(l==0))
        rows = sorted(polys)
        column = coeff_rows(rows, [(i,polys[r]) for i,r in enumerate(rows)], slots)
        certificate, _ = certify([column])
        assert certificate['rank'] == 1
        out[2*degree] = certificate
    return out


def run(dim, src, out):
    start = time.perf_counter()
    out.mkdir(exist_ok=False)
    projection_check = certify_projection(dim)
    receipt = {'dimension':dim,'projection_identities_checked_components':projection_check,
               'source_sha256':digest(Path(__file__)),'host':platform.node()}
    if src is None:
        receipt['pilot'] = pilot(dim)
    else:
        variables = json.loads((src/'normal_variables.json').read_bytes())
        bases = json.loads((src/'basis.json').read_bytes())
        polynomials = json.loads(gzip.decompress((src/'polynomials.json.gz').read_bytes()))
        rec = {}
        for order in ('0','2','4'):
            names = bases['groups'][order]['basis']
            p = polynomials['groups'][order]
            cols = [coeff_rows(p['rows'],p['coeffs_by_pattern'][name],variables['free_slots']) for name in names]
            certificate, expanded = certify(cols)
            certificate.update({'basis': names,'common_denominator':6*p['denominator']})
            rec[order] = certificate
            write(out/f'constraints{order}.json.gz',expanded)
        write(out/'kernel.json',rec)
        receipt['inputs'] = {name:digest(src/name) for name in ('normal_variables.json','basis.json','polynomials.json.gz')}
        receipt['ranks'] = [rec[k]['rank'] for k in ('0','2','4')]
    receipt['compute_s'] = time.perf_counter()-start
    receipt['peak_rss_KiB'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    write(out/'receipt.json',receipt)
    print(json.dumps(receipt))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('dimension',type=int)
    ap.add_argument('output',type=Path)
    ap.add_argument('--source',type=Path)
    args = ap.parse_args()
    run(args.dimension,args.source,args.output)
