"""Generate the affine operator basis by exact rational elimination."""
import argparse
from fractions import Fraction
from functools import lru_cache
import itertools
import gzip
import json
from pathlib import Path

from scipy import sparse

from conservation import conservation
from expressions import library
from jetpoly import JETS, freeze, polynomial, derivative, boost, rotation, multiply, add, VEL


AXIS = "xyz"
PERMS = list(itertools.permutations(range(3)))
UNIT = (0, 1, 2, 4, 0)



def accumulate(dst, source, factor=1):
    for row, val in source.items():
        new = dst.get(row, 0) + val * factor
        if new:
            dst[row] = new
        elif row in dst:
            del dst[row]


class ColumnSpan:
    """Sparse elimination over Q. Combination vectors refer to submitted columns."""
    def __init__(self):
        self.pivots = {}

    def reduce(self, value, combination, insert=False):
        value = dict(value)
        combination = dict(combination)
        while value:
            pivot = max(value)
            coef = value[pivot]
            if pivot not in self.pivots:
                if insert:
                    inv = Fraction(1, coef)
                    self.pivots[pivot] = (
                        {k:v*inv for k,v in value.items()},
                        {k:v*inv for k,v in combination.items()},
                    )
                return False, combination
            basis, representation = self.pivots[pivot]
            accumulate(value, basis, -coef)
            accumulate(combination, representation, -coef)
        return True, combination


@lru_cache(maxsize=None)
def image(tree, perm):
    op = tree[0]
    if len(tree)==1:
        return (VEL[perm[VEL.index(op)]],) if op in VEL else tree
    if op == "Mul":
        factors = []
        for sub in tree[1:]:
            item = image(sub, perm)
            factors.extend(item[1:] if item[0]=="Mul" else [item])
        return ("Mul", *sorted(factors))
    axes = [AXIS[perm[AXIS.index(k)]] for k in op[1:]]
    inner = image(tree[1],perm)
    if inner[0].startswith("D"):
        axes.extend(inner[0][1:])
        inner = inner[1]
    return ("D"+"".join(sorted(axes)),inner)


@lru_cache(maxsize=None)
def mask(tree):
    op = tree[0]
    bits = 1 << VEL.index(op) if op in VEL else 0
    if op.startswith("D"):
        for axis in op[1:]:
            bits ^= 1 << AXIS.index(axis)
    for sub in tree[1:]:
        bits ^= mask(sub)
    return bits


def orbits(trees,ids):
    catalog = {image(trees[n],PERMS[0]):n for n in reversed(ids)}
    seen = set()
    for n in ids:
        parity = mask(trees[n])
        for eq,m in enumerate(UNIT):
            if parity != m or (eq,n) in seen:
                continue
            orbit = set()
            for perm in PERMS:
                q = eq if eq in (0,4) else 1+perm[eq-1]
                orbit.add((q,catalog[image(trees[n],perm)]))
            if (eq,n) not in orbit:  # syntax duplicate maps onto its first representative
                continue
            seen.update(orbit)
            yield sorted(orbit)


def pack_coeffs(poly):
    return [[k,v.numerator,v.denominator] for k,v in sorted(poly.items())]


def components(trees, orbit):
    rhs = [{} for _ in range(5)]
    for eq,n in orbit:
        accumulate(rhs[eq],polynomial(trees[n]))
    return rhs


def residual(rhs):
    rows={}
    for eq, poly in enumerate(rhs):
        for (field,mon),value in conservation(poly).items():
            rows[("c",eq,field,mon)] = value
        # On signed-permutation-invariant columns one rotation plane and one
        # boost component suffice. Conjugation by the permutations gives all.
        rotated=rotation(poly,0,1)
        if eq==1:
            accumulate(rotated,rhs[2])
        if eq==2:
            accumulate(rotated,rhs[1],-1)
        rows.update({("r",eq,mon):v for mon,v in rotated.items()})
        transformed=boost(poly,0)
        if eq==1:
            accumulate(transformed,rhs[0])
        if eq==4:
            accumulate(transformed,rhs[1])
        rows.update({("g",eq,mon):v for mon,v in transformed.items()})
    return rows


def inhomogeneous():
    density=polynomial(("rho",))
    U=[density,*[multiply(density,polynomial((v,))) for v in VEL],polynomial(("E",))]
    return {("g",eq,mon):val for eq,poly in enumerate(U) for mon,val in derivative(poly,0).items()}



def compile_basis():
    pool = [e.pack() for e in library()]
    trees = [freeze(t) for t in pool]
    ids = list(range(len(trees)))
    scalar = ColumnSpan()
    for n in ids:
        scalar.reduce(polynomial(trees[n]), {n: 1}, True)
    gauge = 5 * (len(ids) - len(scalar.pivots))
    del scalar
    print("Candidate coefficients:", 5 * len(ids), flush=True)
    orbit_list=list(orbits(trees,ids))
    image_span=ColumnSpan()
    system=ColumnSpan()
    solutions=[]
    row_ids={}
    for oid,orb in enumerate(orbit_list):
        rhs=components(trees,orb)
        raw={(j,m):v for j,p in enumerate(rhs) for m,v in p.items()}
        dependent,_=image_span.reduce(raw,{oid:1},True)
        if dependent:
            continue
        column=residual(rhs)
        compact={}
        for key,v in column.items():
            compact[row_ids.setdefault(key,len(row_ids))]=v
        dep, coeff=system.reduce(compact,{oid:1},True)
        if dep:
            solutions.append(coeff)

    target=inhomogeneous()
    compact_b={row_ids.setdefault(key,len(row_ids)):v for key,v in target.items()}
    feasible,part=system.reduce(compact_b,{},False)
    if not feasible:
        raise ArithmeticError("Inconsistent Galilean time term")
    part={k:-v for k,v in part.items()}

    accepted = [part, *solutions]
    ncols = 5 * len(accepted)
    rank = len(ids) * 5 - gauge - len(solutions)
    print("Constraint rank:", rank, "Independent directions:", len(solutions))
    scalar_outputs = ColumnSpan()
    projection = []
    projected_indices = set()
    records = []
    for sid,sol in enumerate(accepted):
        values=[{} for _ in range(5)]
        reps=[{} for _ in range(5)]
        for k,coef in sol.items():
            for eq,n in orbit_list[k]:
                accumulate(values[eq],polynomial(trees[n]),coef)
                accumulate(reps[eq],{n:1},coef)
        check=residual(values)
        if sid==0:
            accumulate(check,target,-1)
        if check:
            raise ArithmeticError(("residual",sid,list(check.items())[:1]))
        for eq,p in enumerate(values):
            cid=5*sid+eq
            dep,comb=scalar_outputs.reduce(p,{cid:1},True)
            if not dep:
                projection.append(cid)
                projected_indices.update(reps[eq])
            records.append((cid,dep,pack_coeffs(reps[eq]),pack_coeffs(comb)))
    piv, raw = projection, sorted(projected_indices)
    rid={i:n for n,i in enumerate(raw)}; pid={i:n for n,i in enumerate(piv)}
    lifts=sparse.lil_matrix((len(piv),ncols)); native=sparse.lil_matrix((len(raw),ncols))
    rows={}
    for cid,dep,trees_rep,rel in records:
        eq=cid%5; direction=cid//5
        if dep:
            rr=dict((k,Fraction(n,d)) for k,n,d in rel)
            if rr.pop(cid) != 1:
                raise ArithmeticError('Invalid dependency pivot')
            for k,v in rr.items(): lifts[pid[k],cid]=-float(v)
        else:
            lifts[pid[cid],cid]=1
        poly={}
        for t,n,d in trees_rep:
            w=Fraction(n,d); native[rid[t],cid] += float(w)
            accumulate(poly,polynomial(trees[t]),w)
        for m,v in poly.items(): rows.setdefault((eq,m),{})[direction]=v

    keys = sorted(rows)
    exact = [[[j,v.numerator,v.denominator] for j,v in sorted(rows[k].items())] for k in keys]

    def pack(m):
        coo = m.tocsr().tocoo()
        return [coo.data.tolist(),coo.row.tolist(),coo.col.tolist(),coo.shape]

    return dict(jet_labels=JETS, expanded_rows=keys, expanded_exact=exact,
                expressions=[pool[i] for i in raw], components=projection,
                direct=pack(native), lift=pack(lifts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    operators = compile_basis()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.output, "xt") as stream:
        json.dump(operators, stream, separators=(",", ":"))
