"""Exact metric jets in old and nonlinear local coordinates, with directional checks."""
import argparse
import json
from fractions import Fraction as F
from itertools import combinations_with_replacement, permutations, product
from pathlib import Path
from random import Random
from math import prod
import numpy as np
import sympy as sp

D = range(4)
PAIRS = tuple(combinations_with_replacement(D, 2))
SEEDS = {('schwarzschild','training'): 810010, ('kasner','training'): 820010,
         ('schwarzschild','holdout'): 910010, ('kasner','holdout'): 920010}


def shape_zeros(*dims):
    return np.zeros(dims, dtype=object)


def serialize(a):
    if isinstance(a, np.ndarray):
        return serialize(a.tolist())
    if isinstance(a, (list,tuple)):
        return [serialize(x) for x in a]
    return str(a)


def point_for(space, i):
    if space == 'schwarzschild':
        return [F(i-7,9),F(17+i,5),F(2*i-13,17),F((7*i)%23-9,13)], None
    s = F(11+i,15)
    return [s**7,F(i-4,7),F((5*i)%17-7,11),F((3*i)%19-5,13)], s


def native_jets(space, point, s):
    g,dg,ddg = shape_zeros(4,4),shape_zeros(4,4,4),shape_zeros(4,4,4,4)
    if space=='kasner':
        t=point[0]
        g[0,0]=-1
        for i,n in enumerate((-4,6,12),1):
            power=F(n,7)
            g[i,i]=s**n
            dg[i,i,0]=power*g[i,i]/t
            ddg[i,i,0,0]=power*(power-1)*g[i,i]/(t*t)
        return g,dg,ddg
    _,r,u,v=point
    q=1+u*u+v*v
    g[0,0]=-(1-2/r)
    dg[0,0,1]=-2/r**2
    ddg[0,0,1,1]=4/r**3
    g[1,1]=r/(r-2)
    dg[1,1,1]=-2/(r-2)**2
    ddg[1,1,1,1]=4/(r-2)**3
    for i in (2,3):
        g[i,i]=4*r*r/q**2
        dg[i,i,1]=8*r/q**2
        ddg[i,i,1,1]=8/q**2
        for c,x in ((2,u),(3,v)):
            dg[i,i,c]=-16*r*r*x/q**3
            ddg[i,i,c,1]=ddg[i,i,1,c]=-32*r*x/q**3
            for d,y in ((2,u),(3,v)):
                ddg[i,i,c,d]=96*r*r*x*y/q**4-int(c==d)*16*r*r/q**3
    return g,dg,ddg


def coordinate_map(split, seed):
    rng=Random(seed)
    k,m=rng.sample([1,2,3],2)
    left,right=np.eye(4,dtype=object),np.eye(4,dtype=object)
    left[0,k]=rng.choice((-2,-1,1,2))
    right[m,0]=rng.choice((-2,-1,1,2))
    J=left@right
    if split=='holdout':
        P=np.eye(4,dtype=object)[:,[0,2,3,1]]
        J=right@left@P
        J[:,0]*=-1
    H,T=shape_zeros(4,4,4),shape_zeros(4,4,4,4)
    terms=[]
    for order,derivatives in ((2,H),(3,T)):
        available=list(combinations_with_replacement(D,order))
        for a in D:
            for slots in rng.sample(available, 3 if split=='training' else 5):
                coeff=rng.choice((-3,-2,-1,1,2,3))
                terms.append([a,list(slots),coeff])
                # Count the permutations of differentiated factors, including repeats.
                for p in permutations(slots):
                    derivatives[(a,*p)]+=coeff
    assert abs(sp.Matrix(J.tolist()).det())==1 and any(J[0,1:]) and any(J[1:,0])
    assert np.any(H) and np.any(T)
    return J,H,T,terms


def pullback(g,dg,ddg,J,H,T):
    derivative=shape_zeros(4,4,4)
    second=shape_zeros(4,4,4,4)
    E=[sum(dg[:,:,a]*J[a,c] for a in D) for c in D]
    for c in D:
        Jc=H[:,:,c]
        derivative[:,:,c]=Jc.T@g@J+J.T@E[c]@J+J.T@g@Jc
        for d in D:
            Jd=H[:,:,d]
            Jcd=T[:,:,c,d]
            Ecd=sum(dg[:,:,a]*H[a,c,d] for a in D)+sum(ddg[:,:,a,b]*J[a,c]*J[b,d] for a in D for b in D)
            second[:,:,c,d]=(Jcd.T@g@J + J.T@g@Jcd + Jc.T@g@Jd + Jd.T@g@Jc
                             + Jc.T@E[d]@J + J.T@E[d]@Jc + Jd.T@E[c]@J + J.T@E[c]@Jd + J.T@Ecd@J)
    return J.T@g@J,derivative,second


def series_mult(a,b):
    return [sum(a[j]*b[k-j] for j in range(k+1)) for k in range(3)]


def series_pow(a, power, base=None):
    p=F(power)
    if base is None:
        assert p.denominator==1
        base=a[0]**int(p)
    z,w=F(a[1],a[0]),F(a[2],a[0])
    return [base,base*p*z,base*(p*w+p*(p-1)*z*z/2)]


def check_chart(space,point,s,J,terms,g,dg,ddg):
    # Directly substitute the polynomial map in each analytic metric on 10 lines
    # through zero. Extract the constant, linear, and quadratic coefficients.
    # This evaluation does not call native_jets or pullback.
    for c,d in PAIRS:
        v=[int(j==c or j==d) for j in D]
        path=[[point[a],sum(J[a,i]*v[i] for i in D),0] for a in D]
        Jseries=[J.copy(),shape_zeros(4,4),shape_zeros(4,4)]
        for a,slots,coef in terms:
            if len(slots)==2:
                path[a][2]+=coef*prod(v[i] for i in slots)
            for offset,i in enumerate(slots):
                mult=prod(v[j] for j in slots[:offset]+slots[offset+1:])
                Jseries[len(slots)-1][a,i]+=coef*mult
        if space=='schwarzschild':
            _,r,u,w=path
            invr=series_pow(r,-1)
            lapse=[1-2*invr[0],-2*invr[1],-2*invr[2]]
            q=[x+y for x,y in zip(series_mult(u,u),series_mult(w,w))]
            q[0]+=1
            angular=[4*z for z in series_mult(series_mult(r,r),series_pow(q,-2))]
            diag=[[-a for a in lapse],series_pow(lapse,-1),angular,angular]
        else:
            diag=[[-1,0,0]]+[series_pow(path[0],F(n,7),s**n) for n in (-4,6,12)]
        series=[np.diag(np.array([diag[a][k] for a in D],dtype=object)) for k in range(3)]
        check=[sum(Jseries[i].T@series[j]@Jseries[k-i-j] for i in range(k+1) for j in range(k+1-i)) for k in range(3)]
        assert np.array_equal(check[0],g)
        assert np.array_equal(check[1],sum(dg[:,:,i] for i in D if v[i]))
        assert np.array_equal(2*check[2],sum(ddg[:,:,i,j] for i in D for j in D if v[i] and v[j]))


def build(split):
    out=[]
    indices=range(12) if split=='training' else range(12,16)
    for space in ('schwarzschild','kasner'):
        coords=['t','r','u','v'] if space=='schwarzschild' else ['t','x','y','z']
        for i in indices:
            point,s=point_for(space,i)
            native=native_jets(space,point,s)
            point_id=f'{space}-{i:02d}'
            for chart in ('original','mixed'):
                seed=SEEDS[space,split]+i
                if chart=='mixed':
                    J,H,T,terms=coordinate_map(split,seed)
                    g,dg,ddg=pullback(*native,J,H,T)
                else:
                    J=np.eye(4,dtype=object)
                    terms=[]
                    g,dg,ddg=native
                assert sp.Matrix(g.tolist()).det()<0
                check_chart(space,point,s,J,terms,g,dg,ddg)
                out.append(dict(id=f'{point_id}-{chart}',spacetime=space,chart=chart,
                    point_id=point_id,point=serialize(point),s=None if s is None else str(s),
                    g=serialize(g),dg=serialize(dg),ddg=serialize(ddg),J=serialize(J),
                    map=dict(old_coordinates=coords,origin_in_new_coordinates=['0']*4,
                             coefficients=terms,seed=seed if chart=='mixed' else None,
                             convention='old point + J z + sum coeff * product z[slot]; slots zero-based')))
    return out


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args()
    if not args.output.is_dir():
        parser.error('--output must name an existing run directory')
    paths={k:args.output/(k+'.json') for k in ('training','holdout')}
    if any(p.exists() for p in paths.values()):
        raise FileExistsError('Sample destination already exists')
    samples={split:build(split) for split in paths}
    a,b=(set(r['point_id'] for r in rows) for rows in samples.values())
    assert a.isdisjoint(b) and len(a)==24 and len(b)==8
    for split,data in samples.items():
        with paths[split].open('x') as fp:
            json.dump(data,fp,separators=(',',':'))


if __name__=='__main__':
    main()
