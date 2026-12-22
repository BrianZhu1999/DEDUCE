"""Exact four-dimensional metric jets and contraction of frozen slot patterns."""
from collections import Counter
from itertools import combinations_with_replacement, permutations, product
from math import factorial, prod
from random import Random

import numpy as np
import sympy as sp

ROWS = tuple(combinations_with_replacement(range(4), 2))
ETA = (-1, 1, 1, 1)
SLOTS = {k:np.indices((4,)*k).reshape(k,-1) for k in (4,6)}


def general_jet(seed):
    rng = Random(seed)
    L = np.eye(4,dtype=object)
    for a,b in ROWS:
        if a != b:
            L[a,b] = rng.randint(-2,2)
    diagonal = [-rng.randint(1,4)] + [rng.randint(1,4) for _ in range(3)]
    g = L.T @ np.diag(np.array(diagonal,dtype=object)) @ L
    dg = np.zeros((4,4,4),dtype=object)
    ddg = np.zeros((4,4,4,4),dtype=object)
    for a,b in ROWS:
        for c in range(4):
            dg[a,b,c] = dg[b,a,c] = rng.randint(-5,5)
        for c,d in ROWS:
            value = rng.randint(-5,5)
            for i,j in ((a,b),(b,a)):
                ddg[i,j,c,d] = ddg[i,j,d,c] = value
    return g,dg,ddg,dict(seed=seed,diagonal=diagonal,L=L.tolist())


def flat_jet(seed, degree=3):
    if degree not in (2,3):
        raise ValueError('Map degree must be 2 or 3')
    rng=Random(seed)
    hess=np.zeros((4,4,4),dtype=object)
    third=np.zeros((4,4,4,4),dtype=object)
    coefficients=[]
    for order,tensor in ((2,hess),(3,third)):
        if order>degree:
            break
        for alpha in range(4):
            for slots in combinations_with_replacement(range(4),order):
                coefficient=rng.randint(-3,3)
                coefficients.append([alpha,list(slots),coefficient])
                derivative=coefficient*prod(factorial(k) for k in Counter(slots).values())
                for perm in set(permutations(slots)):
                    tensor[(alpha,*perm)]=derivative
    dg=np.zeros((4,4,4),dtype=object)
    ddg=np.zeros((4,4,4,4),dtype=object)
    for a,b,c in product(range(4),repeat=3):
        dg[a,b,c]=ETA[b]*hess[b,a,c]+ETA[a]*hess[a,b,c]
        for d in range(4):
            ddg[a,b,c,d]=(ETA[b]*third[b,a,c,d]+ETA[a]*third[a,b,c,d]
                +sum(ETA[k]*(hess[k,a,c]*hess[k,b,d]+hess[k,a,d]*hess[k,b,c]) for k in range(4)))
    return np.diag(np.array(ETA,dtype=object)),dg,ddg,dict(seed=seed,degree=degree,coefficients=coefficients)


def integer_form(array):
    """Express a finite rational array as an integer numerator and one denominator."""
    raw=np.asarray(array,dtype=object)
    qq=[sp.Rational(v) for v in raw.flat]
    if any(isinstance(v,(float,np.floating,sp.Float)) for v in raw.flat):
        raise TypeError('Exact rational input required')
    denom=int(sp.ilcm(*(x.q for x in qq)))
    nums=np.array([int(x*denom) for x in qq],dtype=object).reshape(raw.shape)
    return nums,denom


def evaluate(operators,g,dg,ddg):
    """Rows are upper triangular pairs; covariant jets ordered g[a,b,c] and g[a,b,c,d]."""
    g,gs=integer_form(g)
    dg,ds=integer_form(dg)
    ddg,dds=integer_form(ddg)
    inv,ins=integer_form(sp.Matrix(g.tolist()).inv()*gs)
    assert g.shape==(4,4) and dg.shape==(4,4,4) and ddg.shape==(4,4,4,4)
    assert np.array_equal(g,g.T) and np.array_equal(dg,dg.swapaxes(0,1))
    assert np.array_equal(ddg,ddg.swapaxes(0,1)) and np.array_equal(ddg,ddg.swapaxes(2,3))
    first=SLOTS[6]
    values={'D2':ddg.ravel(),'D1D1':dg[tuple(first[:3])]*dg[tuple(first[3:])]}
    out=sp.zeros(10,len(operators))
    for j,op in enumerate(operators):
        family=op['family']
        slots=SLOTS[4 if family=='D2' else 6]
        denominator=(dds if family=='D2' else ds*ds)*ins**len(op['pairs'])
        contracted=values[family].copy()
        for a,b in op['pairs']:
            contracted*=inv[slots[a],slots[b]]
        if op['trace']:
            total=np.sum(contracted)
            for k,(a,b) in enumerate(ROWS):
                out[k,j]=sp.Rational(total*g[a,b],denominator*gs)
        else:
            a,b=op['free']
            tensor=np.zeros((4,4),dtype=object)
            np.add.at(tensor,(slots[a],slots[b]),contracted)
            for k,(a,b) in enumerate(ROWS):
                out[k,j]=sp.Rational(tensor[a,b]+tensor[b,a],2*denominator)
    return out
