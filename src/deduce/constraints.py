"""Integer affine elimination. Slot 0 denotes the constant, variables start at 1."""
import math
from fractions import Fraction
from itertools import zip_longest
from collections import Counter

work = Counter()

def primitive(row):
    row = {k:v for k,v in row.items() if v}
    if not row:
        return {}
    divisor = math.gcd(*row.values())
    if row[max(row)] < 0:
        divisor = -divisor
    return {k:v//divisor for k,v in row.items()}

def cancellation(row, base, pivot):
    if pivot not in row:
        return row
    a,b = row[pivot],base[pivot]
    g = math.gcd(a,b)
    a,b = a//g,b//g
    combination = {k:b*v for k,v in row.items()}
    for k,v in base.items():
        combination[k] = combination.get(k,0)-a*v
    return primitive(combination)

def impose(system, row):
    work["impose"] += 1
    for k in sorted(set(row)&system.keys(),reverse=True):
        row = cancellation(row,system[k],k)
    if not row:
        return system
    p=max(row)
    if p==0:
        return None
    result={k:cancellation(r,row,p) for k,r in system.items()}
    result[p]=row
    return result

def signature(system):
    return tuple((p,tuple(sorted(r.items()))) for p,r in sorted(system.items()))

def rational(x):
    if isinstance(x,float):
        if not x.is_integer() or abs(x) > 2**53:
            raise TypeError("non-integral float in exact constraint")
    return Fraction(x)

def exact(n, rows, rhs):
    """Block-independent sparse echelon solve. No floats or normal equations."""
    system={}
    for row, target in zip_longest(rows,rhs):
        if row is None or target is None:
            raise ValueError("row/rhs mismatch")
        if any(i<0 or i>=n for i in row):
            raise IndexError("constraint column")
        q = {int(k)+1:rational(v) for k,v in row.items() if v}
        q[0]=-rational(target)
        d=math.lcm(*(v.denominator for v in q.values()))
        r=primitive({i:int(v*d) for i,v in q.items()})
        while r:
            p=max(r)
            if p==0:
                raise ValueError("inconsistent affine constraint")
            if p not in system:
                system[p]=r
                break
            r=cancellation(r,system[p],p)
        work["rows"]+=1
    # Each pivot only depends on earlier variables. Propagate sparse affine maps.
    base=[Fraction(0)]*n
    maps=[]
    directions=[]
    for p in range(1,n+1):
        if p not in system:
            maps.append({len(directions):Fraction(1)})
            directions.append({p-1:Fraction(1)})
            continue
        r=system[p]
        a={}
        for j,x in r.items():
            if j==p:
                continue
            v=Fraction(-x,r[p])
            if j==0:
                base[p-1]+=v
                continue
            base[p-1]+=v*base[j-1]
            for k,c in maps[j-1].items():
                a[k]=a.get(k,0)+c*v
        maps.append({k:v for k,v in a.items() if v})
        for k,v in maps[-1].items():
            directions[k][p-1]=v
    work["pivots"]+=len(system)
    return base,directions

def expand(base,directions,coeffs):
    result=list(base)
    for col,value in zip_longest(directions,coeffs):
        if col is None or value is None:
            raise ValueError("number of coordinates")
        for i,v in col.items():
            result[i]+=v*value
            work["expanded"]+=1
    return result

def forced_zero(base,directions):
    possible={i for i,b in enumerate(base) if b}
    for col in directions:
        possible.update(i for i,v in col.items() if v)
    return set(range(len(base)))-possible

def combine(terms):
    # Keys include the output number: never cancel two different equations.
    result={}
    for eq,monomials in terms.items():
        row=result.setdefault(str(eq),{})
        for mon,value in monomials.items():
            if not math.isfinite(float(value)):
                raise ArithmeticError("nonfinite coefficient")
            if value:
                row[mon]=row.get(mon,0)+value
    return {eq:{t:v for t,v in r.items() if v} for eq,r in result.items()}
