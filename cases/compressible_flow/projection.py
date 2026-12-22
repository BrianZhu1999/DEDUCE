"""Project cell-centred observations onto common space-time test functions."""
from collections import Counter
from expressions import is_diff, Expr, unpack
import math

import h5py
import numpy as np
from numpy.polynomial import Polynomial
from scipy import sparse
import torch


FIELDS = ('rho','u','v','w','p','T','E')
AXES = 'xyz'


def compact_weights(coords, width, count, max_order):
    n=len(coords)
    if n==1:return [np.ones((1,1))]+[np.zeros((1,1)) for _ in range(max_order)]
    width=min(max(width,11), n if n%2 else n-1)
    if width<9:raise ValueError('At least nine observations per differentiated axis required')
    half=width//2;centers=np.unique(np.linspace(half,n-half-1,count).astype(int))
    spacing=float(coords[1]-coords[0]);z=np.linspace(-1,1,width)
    poly=Polynomial([1,0,-1])**6
    g,gw=np.polynomial.legendre.leggauss(12)
    weights=np.zeros((max_order+1,width))
    for interval in range(width-1):
        points=(z[interval+1]+z[interval])/2+(z[interval+1]-z[interval])/2*g
        qw=(z[interval+1]-z[interval])/2*gw
        first=max(0,min(interval-3,width-9));inds=np.arange(first,first+9)
        basis=np.ones((len(points),9))
        for j,index in enumerate(inds):
            for other in inds:
                if other!=index:basis[:,j]*=(points-z[other])/(z[index]-z[other])
        for k in range(max_order+1):weights[k,inds]+=((qw*poly.deriv(k)(points))[:,None]*basis).sum(0)
    mats=[]
    for k in range(max_order+1):
        mat=np.zeros((len(centers),n));local=weights[k]/weights[0].sum()/(half*spacing)**k
        for i,c in enumerate(centers):mat[i,c-half:c+half+1]=local
        mats.append(mat)
    return mats

def periodic_weights(coords,kmax,max_order):
    n=len(coords);L=float(coords[1]-coords[0])*n;xx=coords-coords[0]
    mats=[]
    for order in range(max_order+1):
        rows=[np.ones(n) if order==0 else np.zeros(n)]
        for k in range(1,min(kmax,n//2-1)+1):
            phase=2*np.pi*k*xx/L+order*np.pi/2
            factor=(2*np.pi*k/L)**order
            rows.extend((factor*np.cos(phase),factor*np.sin(phase)))
        mats.append(np.array(rows)/n)
    return mats


class Block:
    def __init__(self,fields,coords,axes,boundary,device,split,kmax=4,weak_rows=0,
                 observation_mask=None,weak_row_seed=0,weak_width=None):
        self.observation_metadata={}
        self.coords=coords;self.axes=['t',*axes];self.shape=next(iter(fields.values())).shape
        self.device=device;self.split=split;self.boundary=boundary;self.stencils={}
        self.observation_mask = (torch.as_tensor(observation_mask.reshape(-1,1),device=device,
                               dtype=torch.float64) if observation_mask is not None else None)
        self.observation_fraction = (float(observation_mask.mean())
                                     if observation_mask is not None else 1.0)
        self.full_observation = observation_mask is None or bool(np.all(observation_mask == 1))
        self.fields={k:torch.as_tensor(v.reshape(-1,1),device=device,dtype=torch.float64) for k,v in fields.items()}
        self.weights=[]
        for axis,coord in coords.items():
            if axis=='t':ww=compact_weights(coord,31,min(8,max(3,len(coord)//4)),2)
            elif len(axes)==1 or boundary.get(axis)!='periodic':
                default_width=max(13,int(.3*len(coord))//2*2+1)
                ww=compact_weights(coord,weak_width if weak_width is not None else default_width,
                                   24 if len(axes)==1 else 6,4)
            else:ww=periodic_weights(coord,kmax,4)
            self.weights.append([torch.as_tensor(w,device=device,dtype=torch.float64) for w in ww])
        self.full_rows=int(np.prod([w[0].shape[0] for w in self.weights]))
        self.row_indices=None
        self.rows = self.full_rows

    def derivative(self,value,letters):
        value=value.reshape(*self.shape,-1)
        for a in sorted(set(letters)):
            order=letters.count(a);axis=self.axes.index(a);n=self.shape[axis]
            dx=float(self.coords[a][1]-self.coords[a][0])
            if self.boundary.get(a)=='periodic':
                k=2*np.pi*torch.fft.rfftfreq(n,d=dx,device=value.device,dtype=value.dtype)
                factor=(1j*k)**order
                if order%2 and n%2==0:factor[-1]=0
                shape=[1]*value.ndim;shape[axis]=len(k)
                value=torch.fft.irfft(torch.fft.rfft(value,dim=axis)*factor.reshape(shape),n=n,dim=axis)
            else:
                key=(a,order)
                if key not in self.stencils:
                    width=min(11,n);mat=np.zeros((n,n))
                    for i in range(n):
                        inds=np.arange(max(0,min(i-width//2,n-width)),max(0,min(i-width//2,n-width))+width)
                        offsets=(inds-i).astype(float);target=np.zeros(width);target[order]=math.factorial(order)
                        mat[i,inds]=np.linalg.solve(np.array([offsets**j for j in range(width)]),target)/dx**order
                    self.stencils[key]=torch.as_tensor(mat,device=value.device,dtype=value.dtype)
                value=torch.tensordot(self.stencils[key],value,dims=([1],[axis])).movedim(0,axis)
        return value.reshape(-1,value.shape[-1])
    def project(self,value,letters='',time_order=0):
        q=value.reshape(*self.shape,-1)
        for axis,name in enumerate(self.axes):
            order=time_order if name=='t' else letters.count(name)
            if order:q=q-q.select(axis,0).unsqueeze(axis)
            w=self.weights[axis][order]*((-1)**order)
            q=torch.tensordot(w,q,dims=([1],[axis])).movedim(0,axis)
        q=q.reshape(self.full_rows,-1)
        return q


class Evaluator:
    def __init__(self,block):
        self.block=block;self.cache={};self.weak_cache={};self.hits=0;self.computed=0;self.projected=0
    def transient_batch(self, exprs):
        """Evaluate a candidate batch without retaining candidate-sized tensors.

        Search-layer candidates only read the frozen prefix cache.  Keeping every
        transient column in ``self.cache`` creates thousands of Python objects and
        forces the prefix cache to be rebuilt after every batch.  This path keeps
        the same tensor operations while returning the batch as one dense tensor.
        """
        if not exprs:
            return torch.empty((int(np.prod(self.block.shape)), 0),
                               device=self.block.device, dtype=torch.float64)
        if all(e in self.cache for e in exprs):
            return torch.cat([self.cache[e].to(self.block.device) for e in exprs], 1)
        signature={(e.depth,e.op) for e in exprs if e not in self.cache}
        if len(signature)==1 and all(e not in self.cache for e in exprs):
            op=exprs[0].op
            if not exprs[0].args:
                return torch.cat([self.block.fields[e.op] for e in exprs],1)
            a=self.transient_batch([e.args[0] for e in exprs])
            if op in ('Add','Mul','Div'):
                b=self.transient_batch([e.args[1] for e in exprs])
                return {'Add':torch.add,'Mul':torch.mul,'Div':torch.div}[op](a,b)
            if is_diff(op):return self.block.derivative(a,op[1:])
            return {'Sin':torch.sin,'Cos':torch.cos,'Tanh':torch.tanh}[op](a)
        columns=[None]*len(exprs);groups={}
        for i,e in enumerate(exprs):
            if e in self.cache:columns[i]=self.cache[e].to(self.block.device)
            else:groups.setdefault((e.depth,e.op),[]).append((i,e))
        for members in groups.values():
            values=self.transient_batch([e for _,e in members])
            for j,(i,_) in enumerate(members):columns[i]=values[:,j:j+1]
        return torch.cat(columns,1)
    @staticmethod
    def compile_weak_stream_plan(exprs):
        """Compile the expression layout once for all block evaluators.

        The plan contains only expression identities and integer gather layouts;
        block values are still computed independently by each evaluator.
        """
        def plan(e,letters=''):
            while is_diff(e.op):letters+=e.op[1:];e=e.args[0]
            if e.op=='Add':return plan(e.args[0],letters)+plan(e.args[1],letters)
            return [(e,''.join(sorted(letters)))]
        plans=[plan(e) for e in exprs]
        keys=list(dict.fromkeys(k for p in plans for k in p))
        key_index={key:i for i,key in enumerate(keys)}
        groups={}
        for i,key in enumerate(keys):groups.setdefault(key[1],[]).append((i,key[0]))
        layouts=[]
        by_length={}
        for i,p in enumerate(plans):by_length.setdefault(len(p),[]).append(i)
        for length,indices in by_length.items():
            gather=torch.as_tensor([[key_index[k] for k in plans[i]] for i in indices],dtype=torch.long)
            layouts.append((length,tuple(indices),gather))
        return {'plans':plans,'keys':keys,'groups':tuple(groups.items()),'layouts':tuple(layouts)}

    def weak_stream(self, exprs=None, compiled_plan=None):
        """Project a transient batch while preserving shared-prefix reuse."""
        compiled_plan = compiled_plan or self.compile_weak_stream_plan(exprs)
        plans=compiled_plan['plans'];keys=compiled_plan['keys']
        values=[None]*len(keys)
        for i,key in enumerate(keys):
            if key in self.weak_cache:values[i]=self.weak_cache[key].to(self.block.device)
        for letters,members in compiled_plan['groups']:
            pending=[(i,e) for i,e in members if values[i] is None]
            if not pending:continue
            projected=self.block.project(self.transient_batch([e for _,e in pending]),letters)
            for j,(i,_) in enumerate(pending):values[i]=projected[:,j:j+1]
            self.projected+=len(pending)
        base=torch.cat(values,1)
        out=torch.empty((base.shape[0],len(plans)),device=base.device,dtype=base.dtype)
        for length,indices,gather in compiled_plan['layouts']:
            gather=gather.to(device=base.device)
            selected=base[:,gather]
            out[:,torch.as_tensor(indices,device=base.device)]=selected.sum(-1) if length>1 else selected[...,0]
        return out

def phase(value, coords):
    a=value.reshape(9,9,9,-1)
    for j,axis in enumerate(AXES):
        coordinate=coords[axis]
        angle=2*np.pi*coordinate[0]/((coordinate[1]-coordinate[0])*len(coordinate))
        moved=np.moveaxis(a,j,0).copy()
        for k in range(1,5):
            c,s=np.cos(k*angle),np.sin(k*angle)
            x,y=moved[2*k-1:2*k+1].copy()
            moved[2*k-1]=c*x-s*y
            moved[2*k]=s*x+c*y
        a=np.moveaxis(moved,0,j)
    return a.reshape(729,-1)


def cols_target(ev,coords):
    f=ev.block.fields
    values=[f['rho'],*[f['rho']*f[v] for v in 'uvw'],f['E']]
    return phase(np.column_stack([ev.block.project(q,time_order=1).cpu().numpy() for q in values]),coords)


def make_cache(ev,expressions,capacity):
    counts=Counter()
    for e in expressions:
        while is_diff(e.op):
            e=e.args[0]
        stack=[e]
        while stack:
            node=stack.pop()
            counts[node]+=1
            stack.extend(node.args)
    # Rank shared intermediate columns, then build each in dependency order.
    chosen=sorted((e for e,n in counts.items() if e.args and n>=2),key=lambda e:(-counts[e],e.text()))[:capacity]
    ev.cache={Expr(k):v for k,v in ev.block.fields.items()}
    for e in sorted(chosen,key=lambda e:(e.depth,e.text())):
        ev.cache[e]=ev.transient_batch([e]).contiguous()
    return len(chosen)



def load(file, n, window, device):
    sl = slice(20*window, 20*window+21)
    with h5py.File(file) as f:
        coords = {k: f[k][sl if k == "t" else ...] for k in ("t", *AXES)}
        fields = {k: f[k][sl] for k in FIELDS}
    assert all(v.shape == (21,n,n,n) and v.dtype == np.float64 for v in fields.values())
    assert np.allclose(coords["t"], np.arange(61)[sl]*0.004, rtol=0, atol=1.e-14)
    for k in AXES:
        assert np.allclose(coords[k], (np.arange(n)+0.5)*2*np.pi/n, rtol=0, atol=1.e-14)
    b = Block(fields, coords, list(AXES), dict.fromkeys(AXES,"periodic"),
                     device, "projection", kmax=4)
    assert b.rows == 729
    return Evaluator(b), coords


def coordinate_check(block, coords):
    # Independent analytic low-mode field tests common physical origin and signed weak derivatives.
    device = block.device
    x,y,z = [torch.as_tensor(coords[k], device=device) for k in "xyz"]
    spatial = torch.cos(x)[:,None,None]*torch.cos(2*y)[None,:,None]*torch.cos(3*z)[None,None,:]
    values = spatial.expand(block.shape)
    errors = {}
    for letters, index, weight in (("",(1,3,5),0.125), ("xy",(2,4,5),0.25), ("yy",(1,3,5),-0.5)):
        got = phase(block.project(values,letters).cpu().numpy(),coords).reshape(9,9,9)
        expected = np.zeros_like(got)
        expected[index] = weight
        errors[letters or "value"] = float(abs(got-expected).max())
    t = torch.as_tensor(coords["t"],device=device)[:,None,None,None].expand(block.shape)
    got = phase(block.project(t,time_order=1).cpu().numpy(),coords).ravel()
    expected = np.zeros_like(got)
    expected[0] = 1
    errors["time"] = float(abs(got-expected).max())
    assert max(errors.values()) < 1e-12, errors
    return errors




def project(file, n, operators, device):
    expressions = [unpack(item) for item in operators["expressions"]]
    batch, capacity = (4, 24) if n == 96 else (16, 96)
    raw = np.empty((3 * 729, len(expressions)))
    target = np.empty((3 * 729, 5))
    for window in range(3):
        ev, coords = load(file, n, window, device)
        coordinate_check(ev.block, coords)
        make_cache(ev, expressions, capacity)
        sl = slice(729 * window, 729 * (window + 1))
        target[sl] = cols_target(ev, coords)
        for i in range(0, len(expressions), batch):
            cols = ev.weak_stream(expressions[i:i+batch]).cpu().numpy()
            raw[sl, i:i+batch] = phase(cols, coords)
        del ev
    return assemble(raw, target, operators)


def assemble(raw, target, operators):
    def matrix(key):
        values, row, col, shape = operators[key]
        return sparse.csr_matrix((values, (row, col)), shape=shape)

    direct = matrix("direct")
    subset = direct[:, operators["components"]].tocsc()
    scalar = np.asarray((subset.T @ raw.T).T, dtype=np.float64, order="C")
    stack = (scalar @ matrix("lift")).reshape(len(target), -1, 5).transpose(0, 2, 1)
    check = (raw @ direct).reshape(len(target), -1, 5).transpose(0, 2, 1)
    np.testing.assert_allclose(stack, check, rtol=0, atol=1e-11, equal_nan=False)
    if not np.isfinite(target).all() or not np.isfinite(stack).all():
        raise ValueError("Non-finite weak measurements")
    return dict(scalar=scalar, particular=stack[:, :, 0], target=target,
                X=stack[:, :, 1:].reshape(target.size, -1),
                y=(target-stack[:, :, 0]).ravel())
