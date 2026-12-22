"""Evaluate the four frozen contractions and the two algebraic matter tensors over Q."""
import argparse
import csv
from fractions import Fraction
from functools import cache
import hashlib
import json
from math import lcm, prod
from pathlib import Path
import platform
import resource
import sys
import time

import numpy as np
import opt_einsum as oe
import sympy as sp

LIBRARY = Path(__file__).resolve().parent / "inputs/fourth"
TABLE = LIBRARY / "candidates4D.csv"
COLS = ("metric", "order2", "order4_A", "order4_B")


@cache
def catalogue():
    families = {}
    result = []
    with TABLE.open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            name = row['family']
            weights = tuple((i, Fraction(row[key])) for i,key in enumerate(COLS) if Fraction(row[key]))
            if name == 'g':
                assert weights == ((0, Fraction(1)),)
                continue
            if not weights:
                continue
            family = tuple(map(int,name[1:]))
            if name not in families:
                families[name] = json.loads((LIBRARY / f'{name}_orbits.json').read_bytes())
            orbit = families[name][int(row['canonical_orbit'])]
            assert orbit['id'] == int(row['canonical_orbit'])
            result.append((family,orbit['slot_pairs'],weights))
    return result


@cache
def compiled():
    terms = []
    for family,edges,weights in catalogue():
        n = sum(2+d for d in family)
        traced = [n,n+1] in edges
        free = [] if traced else [next(i for i,j in edges if j==external) for external in (n,n+1)]
        labels = [pair for pair in edges if pair[1] < n]
        inverse_count = len(labels)
        start = 0
        for d in family:
            labels.append(range(start,start+2+d))
            start += 2+d
        subscripts = [ ''.join(map(oe.get_symbol,indices)) for indices in labels ]
        equation = ','.join(subscripts)+'->'+''.join(map(oe.get_symbol,free))
        operation = oe.contract_expression(equation,*[(4,)*len(indices) for indices in labels],optimize='greedy')
        terms.append((family,inverse_count,traced,operation,weights))
    return terms


def integers(array):
    a = np.asarray(array,dtype=object)
    values = [Fraction(v) for v in a.flat]
    scale = lcm(*(v.denominator for v in values))
    numerators = [v.numerator*(scale//v.denominator) for v in values]
    return np.array(numerators,dtype=object).reshape(a.shape),scale


def evaluate(jets,matter):
    """Return six covariant symmetric 4x4 arrays, with the two metric indices first in each jet."""
    terms = compiled()
    g = np.asarray(jets[0],dtype=object)
    assert g.shape == (4,4) and np.array_equal(g,g.T)
    gi = np.asarray(sp.Matrix(g).inv().tolist(),dtype=object)
    T = np.asarray(matter,dtype=object)
    assert T.shape == (4,4) and np.array_equal(T,T.T)
    result = np.zeros((6,4,4),dtype=object)
    result[0] = g
    result[4] = T
    result[5] = g*sum(Fraction(v)*Fraction(t) for v,t in zip(gi.flat,T.flat))
    arrays,scales = {},{}
    for d in range(5):
        arrays[d],scales[d] = integers(jets[d])
        assert arrays[d].shape == (4,)*(2+d)
    inv,inv_scale = integers(gi)
    # Clear one common denominator per jet. Arbitrary-precision integers stay exact in contractions.
    with oe.shared_intermediates():
        for family,ninv,traced,operation,weights in terms:
            denominator = inv_scale**ninv * prod(scales[d] for d in family)
            val = operation(*([inv]*ninv),*(arrays[d] for d in family),backend='object')
            if traced:
                val = arrays[0]*val.item()
                denominator *= scales[0]
            else:
                val = val+val.T
                denominator *= 2
            for j,w in weights:
                result[j] += val*(w/denominator)
    return result
