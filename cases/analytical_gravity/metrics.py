"""Analytical metrics, matter fields and their exact partial derivatives."""
from fractions import Fraction
from fractions import Fraction as F
from functools import cache
from itertools import combinations_with_replacement, permutations
import numpy as np
import sympy as sp

COORDS = sp.symbols('x0:4')
LAMBDA, CHI = sp.Rational(1,100), sp.Rational(3,2)
# The public geometry uses Q_geometry**2 = CHI*q_field**2/2 in the unit Maxwell convention.
CHARGE = 1

def diagonal(system):
    a,r,u,v = COORDS
    if system in ('sds','rnds'):
        f = 1-2/r-LAMBDA*r**2/3
        if system=='rnds':
            f += CHI*CHARGE**2/(2*r**2)
        sphere = 4*r**2/(1+u**2+v**2)**2
        return (-f,1/f,sphere,sphere)
    if system not in ('dust','radiation'):
        raise ValueError(system)
    n = 3 if system=='dust' else 4
    W = (LAMBDA*a**2+CHI*a**(2-n))/3
    return (-1/W,a*a,a*a,a*a)


@cache
def derivative_function(expr, directions):
    val = expr
    for index in directions:
        val = val.diff(COORDS[index])
        if not val:
            return None
    n,d = sp.together(val).as_numer_denom()
    assert all(p.q==1 for e in (n,d) for p in e.atoms(sp.Rational))
    return sp.lambdify(COORDS,(n,d),'math', cse=True)


def unpack(record):
    jets = {k:np.zeros((4,)*(k+2),dtype=object) for k in range(5)}
    for slots,value in record['jet']:
        i,j,*der = slots
        val = F(value)
        for order in set(permutations(der)):
            jets[len(der)][i,j,*order] = val
            jets[len(der)][j,i,*order] = val
    matter = np.array([[F(q) for q in row] for row in record['matter']], dtype=object)
    return jets,matter


def make_record(system,point,pid):
    x = tuple(F(z) for z in point)
    entries = []
    for i,expr in enumerate(diagonal(system)):
        for k in range(5):
            for slots in combinations_with_replacement(range(4),k):
                fun = derivative_function(expr,slots)
                if fun:
                    n,d = fun(*x)
                    assert not isinstance(n,float) and not isinstance(d,float)
                    val = F(n,d)
                    if val:
                        entries.append([[i,i,*slots],str(val)])
    g = sp.diag(*[sp.Rational(z) for ij,z in entries if len(ij)==2])
    assert g.shape==(4,4) and g[0,0]<0 and all(g[i,i]>0 for i in range(1,4))
    a,r,_,_=x
    checks = dict(signature=[1,3], det_g=str(g.det()))
    if system in ('dust','radiation'):
        rho = F(1,a**(3 if system=='dust' else 4))
        pressure = rho/3 if system=='radiation' else 0
        T = (rho+pressure)*sp.diag(-g[0,0],0,0,0) + pressure*g
        checks.update(density=str(rho), pressure=str(pressure), W=str(-1/g[0,0]))
    elif system=='rnds':
        field=sp.zeros(4)
        field[0,1] = CHARGE/(r*r)
        field[1,0] = -field[0,1]
        inv=g.inv()
        raised=inv*field*inv
        field_sq=(field.T*raised).trace()
        T=field*inv*field.T-g*field_sq/4
        assert field_sq==-2*CHARGE**2/r**4 and (inv*T).trace()==0
        assert T[0,0]/(-g[0,0])==CHARGE**2/(2*r**4)
        checks.update(f=str(-g[0,0]), F_tr=str(field[0,1]), F_squared=str(field_sq),
                      Maxwell_trace='0', density_static_observer=str(-T[0,0]/g[0,0]), sphere_denominator=str(1+x[2]**2+x[3]**2))
    else:
        T=sp.zeros(4)
    return dict(id=pid,system=system,point=list(map(str,x)),jet=entries,
                matter=[[str(t) for t in row] for row in T.tolist()],checks=checks)


def mannheim_kazanas(params):
    _, r, u, v = COORDS
    beta, gamma, k = (sp.Rational(params[key]) for key in ('beta','gamma','k'))
    f = 1 - 3*beta*gamma - beta*(2-3*beta*gamma)/r + gamma*r - k*r**2
    sphere = 4*r**2/(1+u**2+v**2)**2
    return -f, 1/f, sphere, sphere


def vacuum_record(group, params, point, index):
    x = tuple(map(Fraction, point))
    diag = mannheim_kazanas(params)
    entries = []
    for i, expr in enumerate(diag):
        for order in range(5):
            for slots in combinations_with_replacement(range(4), order):
                function = derivative_function(expr,slots)
                if function is None:
                    continue
                numerator, denominator = function(*x)
                val = Fraction(numerator,denominator)
                if val:
                    entries.append([[i,i,*slots],str(val)])
    _,r,u,v=x
    g = [Fraction(expr.subs(dict(zip(COORDS,x)))) for expr in diag]
    f, sphere = -g[0],g[2]
    assert r>0 and f>0 and sphere>0 and g[1]==1/f and g[3]==sphere
    assert 1+u*u+v*v>0 and all(any(len(ij)==order+2 for ij,_ in entries) for order in range(5))
    return dict(id=f'mk-{group}-{index:02d}', system='mk', group=group, params=params, point=point,
                jet=entries, matter=[['0']*4 for _ in range(4)],
                checks=dict(f=str(f), angular_factor=str(sphere), sphere_denominator=str(1+u*u+v*v),
                            det_g=str(-sphere**2), signature_negative_positive=[1,3]))
