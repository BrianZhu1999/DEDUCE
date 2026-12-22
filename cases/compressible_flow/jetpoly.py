"""Exact differential polynomials on the ideal-gas state manifold (R=1, gamma=5/3).

Each monomial is a sorted tuple of jet IDs with repetitions for powers.
The ordinary partial derivatives are used throughout (no factorial scaling).
"""
from fractions import Fraction
from functools import lru_cache
from itertools import combinations_with_replacement


FIELDS = ("rho", "T", "u", "v", "w")
VEL = FIELDS[2:]
AXES = tuple(a for n in range(5) for a in combinations_with_replacement(range(3), n))
JETS = tuple((field, axes) for field in FIELDS for axes in AXES)
INDEX = {jet: idx for idx, jet in enumerate(JETS)}


def axis_number(axis):
    if isinstance(axis, str):
        return "xyz".index(axis)
    if axis not in (0, 1, 2):
        raise ValueError(f"invalid axis {axis}")
    return axis


def encode(field, axes=()):
    return INDEX[field, tuple(sorted(map(axis_number, axes)))]


def unpack(jet):
    return JETS[jet]


def add(a, b, factor=1):
    result = dict(a)
    for mon, coef in b.items():
        result[mon] = result.get(mon, 0) + coef * factor
        if not result[mon]:
            del result[mon]
    return result


def multiply(a, b):
    result = {}
    for left, x in a.items():
        for right, y in b.items():
            mon = tuple(sorted(left + right))
            result[mon] = result.get(mon, 0) + x*y
    return {m: v for m, v in result.items() if v}


@lru_cache(maxsize=150000)
def _diffmon(mon, axis):
    rows = {}
    for i, jet in enumerate(mon):
        field, axes = JETS[jet]
        new_id = INDEX[field, tuple(sorted(axes + (axis,)))]
        key = tuple(sorted(mon[:i] + (new_id,) + mon[i+1:]))
        rows[key] = rows.get(key, 0) + 1
    return tuple(rows.items())


def derivative(poly, axis):
    axis = axis_number(axis)
    result = {}
    for mon, coef in poly.items():
        for key, multiplicity in _diffmon(mon, axis):
            result[key] = result.get(key, 0) + coef*multiplicity
    return {m: v for m, v in result.items() if v}


def boost(poly, k):
    """Derivative at s=0 of the substitution v_k -> v_k-s."""
    velocity = INDEX[VEL[axis_number(k)], ()]
    result = {}
    for mon, coef in poly.items():
        count = mon.count(velocity)
        if count:
            i = mon.index(velocity)
            result[mon[:i]+mon[i+1:]] = -coef*count
    return result


@lru_cache(maxsize=None)
def _rotate_jet(jet, i, j):
    field, axes = JETS[jet]
    terms = {}
    if field in (VEL[i], VEL[j]):
        replacement, sign = (VEL[j], -1) if field == VEL[i] else (VEL[i], 1)
        terms[INDEX[replacement, axes]] = sign
    for n, axis in enumerate(axes):
        if axis in (i, j):
            replacement, sign = (j, -1) if axis == i else (i, 1)
            changed = tuple(sorted(axes[:n] + (replacement,) + axes[n+1:]))
            new_jet = INDEX[field, changed]
            terms[new_jet] = terms.get(new_jet, 0) + sign
    return tuple(terms.items())


def rotation(poly, i=0, j=1):
    """Infinitesimal rotation with component i -> -j, component j -> i."""
    i, j = axis_number(i), axis_number(j)
    if i == j:
        raise ValueError("rotation axes must differ")
    result = {}
    for mon, coef in poly.items():
        for n, jet in enumerate(mon):
            for other, sign in _rotate_jet(jet, i, j):
                key = tuple(sorted(mon[:n] + (other,) + mon[n+1:]))
                result[key] = result.get(key, 0) + coef*sign
    return {m: v for m, v in result.items() if v}


def freeze(tree):
    return (tree[0], *(freeze(arg) for arg in tree[1:]))


@lru_cache(maxsize=8192)
def polynomial(tree):
    """Return an exact cached polynomial. Callers must treat it as read-only."""
    op, *args = tree
    if op in FIELDS and not args:
        return {(encode(op),): 1}
    if op == "p" and not args:
        return {(encode("rho"), encode("T")): 1}
    if op == "E" and not args:
        rho, temp = encode("rho"), encode("T")
        return {(rho, temp): Fraction(3, 2), **{
            (rho, encode(v), encode(v)): Fraction(1, 2) for v in VEL}}
    if op == "Mul" and len(args) == 2:
        return multiply(polynomial(args[0]), polynomial(args[1]))
    if op == "Add" and len(args) == 2:
        return add(polynomial(args[0]), polynomial(args[1]))
    if op.startswith("D") and len(args) == 1 and op[1:] and all(c in "xyz" for c in op[1:]):
        result = polynomial(args[0])
        for axis in op[1:]:
            result = derivative(result, axis)
        return result
    raise ValueError(f"unsupported tree {tree!r}")
