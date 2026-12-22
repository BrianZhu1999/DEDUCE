"""Periodic conservation residuals for spatial differential polynomials.

The Euler operators annihilate precisely the local total divergences modulo
a field-independent constant.  We also require that constant to vanish.
All inputs use the independent primitive-field jets from jetpoly.
"""

from collections import defaultdict
from itertools import groupby

from jetpoly import derivative, unpack


def conservation(poly):
    """Return a sparse column {(primitive field, jet monomial): coefficient}.

    Use (output index, field, monomial) as the row key when assembling a system.
    Inputs from the same output share rows, so cancellations between columns
    and alternative product-rule trees are retained.
    """
    partial = defaultdict(dict)
    for monomial, coefficient in poly.items():
        offset = 0
        for jet, copies in groupby(monomial):
            count = sum(1 for _ in copies)
            reduced = monomial[:offset] + monomial[offset + 1:]
            values = partial[jet]
            values[reduced] = values.get(reduced, 0) + count * coefficient
            offset += count

    rows = {}
    if poly.get((), 0):
        rows[("constant", ())] = poly[()]
    for jet, values in partial.items():
        field, axes = unpack(jet)
        sign = (-1) ** len(axes)
        for axis in axes:
            values = derivative(values, axis)
        for monomial, coefficient in values.items():
            key = field, monomial
            rows[key] = rows.get(key, 0) + sign * coefficient
    return {key: coefficient for key, coefficient in rows.items() if coefficient}
