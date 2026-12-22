"""Bounded fluid expression grammar."""
from dataclasses import dataclass
from functools import cached_property
import itertools

def is_diff(op):return len(op)>1 and op[0]=='D' and set(op[1:])<=set('xyz')

@dataclass(frozen=True)
class Expr:
    op: str
    args: tuple = ()
    @cached_property
    def size(self): return 1 + sum(a.size for a in self.args)
    @cached_property
    def order(self): return max((a.order for a in self.args), default=0) + (len(self.op)-1 if is_diff(self.op) else 0)
    @cached_property
    def depth(self): return 0 if not self.args else 1 + max(a.depth for a in self.args)
    @cached_property
    def operators(self):return frozenset([self.op]).union(*(a.operators for a in self.args))
    def text(self): return self.op if not self.args else self.op+'('+','.join(a.text() for a in self.args)+')'
    def pack(self): return [self.op, *[a.pack() for a in self.args]]

def unpack(data): return Expr(data[0], tuple(unpack(a) for a in data[1:]))

def make(op, a, b=None):
    if op == 'Identity': return a
    if op in ('Add','Mul'):
        a,b = sorted((a,b), key=lambda e:e.text())
        if op == 'Mul' and a.op == '1': return b
    if op == 'Div' and b.op == '1': return a
    if is_diff(op) and is_diff(a.op):
        return Expr('D'+''.join(sorted(op[1:]+a.op[1:])), a.args)
    return Expr(op, (a,) if b is None else (a,b))


AXES='xyz'
FIELDS=('rho','u','v','w','p','T','E')


def prod(xs):
    xs=sorted(xs,key=lambda e:e.text())
    e=xs[0]
    for q in xs[1:]: e=make('Mul',e,q)
    return e
def library():
    leaves=[Expr(k) for k in FIELDS]; seen=set(); out=[]
    def add(e):
        if e not in seen and e.size<=10 and e.order<=2:
            seen.add(e); out.append(e); return True
        return False
    for e in leaves: add(e)
    for n in (2,3):
        for tup in itertools.combinations_with_replacement(leaves,n): add(prod(tup))
    base=list(out); first=[]
    for e in base:
        for ax in AXES:
            q=make('D'+ax,e); add(q); first.append(q)
    for d in first:
        for f in leaves: add(make('Mul',d,f))
    for i,d in enumerate(first):
        for q in first[i:]: add(make('Mul',d,q))
    comp=[e for e in list(seen) if e.order==1]
    for e in comp:
        for ax in AXES: add(make('D'+ax,e))
    for e in base:
        for ax in AXES:
            for bx in AXES:
                if ax<=bx: add(make('D'+ax+bx,e))
    return sorted(seen,key=lambda e:(e.order,e.size,e.text()))
