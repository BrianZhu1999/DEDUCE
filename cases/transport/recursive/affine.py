"""Physical operators on 1-D differential polynomials; no observations cached."""
from functools import lru_cache
import json
import numpy as np
import sympy as sp

from deduce.constraints import exact, expand, forced_zero, work


@lru_cache(maxsize=1)
def install_memoization():
    from . import physics as p
    p._simplify=lru_cache(maxsize=65536)(p._simplify)
    p._spatial_euler=lru_cache(maxsize=16384)(p._spatial_euler)
    original=p._identity_rows

    @lru_cache(maxsize=65536)
    def decompose(value):
        reduced=p._simplify(value)
        if sp.denom(sp.together(reduced))!=1:
            raise ArithmeticError("the 1-D grammar is polynomial")
        parts=reduced.as_coefficients_dict()
        if any(float(v)!=int(v) for v in parts.values()):
            raise ArithmeticError("noninteger polynomial coefficient")
        return {sp.srepr(k):int(v) for k,v in parts.items() if v}

    def rows(columns,rhs,*,metadata=False):
        sparse=[decompose(x) for x in (*columns,rhs)]
        keys=sorted(set().union(*sparse))
        dense=[[col.get(k,0) for col in sparse] for k in keys]
        scales=[max(map(abs,r)) for r in dense]
        out=([[v/m for v in r[:-1]] for m,r in zip(scales,dense)],
             [r[-1]/m for m,r in zip(scales,dense)])
        work["symbolic_column_cache_hits"]=decompose.cache_info().hits
        return (*out,scales,keys) if metadata else out
    p._identity_rows=rows
    return original


@lru_cache(maxsize=1)
def install():
    from . import physics, contract_runtime
    install_exact(physics, contract_runtime)


def integer_rows(matrix,rhs,scales):
    rows=[]
    targets=[]
    for row,value,m in zip(matrix,rhs,scales,strict=True):
        ints=[]
        for x in (*row,value):
            i=round(float(x)*m)
            if i/m!=x:
                raise ArithmeticError("nonintegral polynomial coefficient")
            ints.append(i)
        rows.append({j:v for j,v in enumerate(ints[:-1]) if v})
        targets.append(ints[-1])
    return rows,targets


def install_exact(p,rt):
    """Enforce unscaled integer constraints before the weighted numerical fit."""
    old=p._compiled_constraints
    def space(n,rows,rhs):
        return exact(n, rows, rhs)

    @lru_cache(8192)
    def compile_exact(exprs,rules,field,order):
        # Keep the original identity extraction and audit its numerical
        # rank; the exact result governs admissibility and all future fits.
        a,b,feasible,rank,labels,scales,keys=old(exprs,rules,field,order)
        n=len(exprs)
        rows,rhs=integer_rows(a,b,scales)
        try:
            _,directions=space(n,rows,rhs)
            valid=True
        except ValueError as e:
            if "inconsistent affine" not in str(e): raise
            valid=False
            _,directions=space(n,rows,[0]*len(rhs))
        if feasible!=valid or rank!=n-len(directions):
            raise ArithmeticError("numerical rank or feasibility mismatch")
        work["affine_compares"]+=1
        return a,b,valid,n-len(directions),labels,scales,keys
    p._compiled_constraints=compile_exact

    def fit(matrix,target,compiled,scales=None,*,return_solver_audit=False):
        if not compiled["feasible"] or len(compiled.get("soft_matrix",[])):
            raise ArithmeticError("outside the exact polynomial protocol")
        n=matrix.shape[1]
        rows,rhs=integer_rows(compiled["matrix"],compiled["rhs"],compiled["row_scales"])
        base,dirs=space(n,rows,rhs)
        impossible=forced_zero(base,dirs)
        work["forced_zero"]+=len(impossible)
        work["exact_fit"]+=1
        # Coordinate normalization uses z=S b; QR rotates free directions
        # only, preserving the historical free-space condition diagnostic.
        S=np.ones(n) if scales is None else np.asarray(scales,float)
        offset=np.asarray(base,float)*S
        if dirs:
            N=np.zeros((n,len(dirs)))
            for k,col in enumerate(dirs):
                for i,v in col.items(): N[i,k]=float(v)*S[i]
            live=[i for i in range(n) if i not in impossible]
            Q,R=np.linalg.qr(N[live],mode="reduced")
            y=target-matrix[:,live]@offset[live]
            z,_,r,s=np.linalg.lstsq(matrix[:,live]@Q,y,rcond=p._RCOND)
            coef=np.asarray(expand(base,dirs,np.linalg.solve(R,z).tolist()),float)*S
        else:
            r,s,coef=0,np.empty(0),offset
        residual=p._constraint_residual(compiled["matrix"],coef/S,compiled["rhs"])
        if residual>p.PHYSICS_TOLERANCE or not np.all(np.isfinite(coef)):
            raise ArithmeticError("exact affine fit reconstruction")
        audit={"solver":"rational_elimination_scaled_qr","forced_zero":sorted(impossible),
               "numerical_identifiability_condition":float(s[0]/s[-1]) if len(s) and s[-1]>0 else None}
        result=(coef,n-len(dirs)+int(r),s)
        return (*result,audit) if return_solver_audit else result
    rt.fit_compiled_contract=fit
