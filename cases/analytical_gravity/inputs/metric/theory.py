"""Construct geometric targets from their definitions; read a previously frozen operator basis."""
import hashlib
import itertools
import json
import platform
import time
from collections import Counter, defaultdict
from fractions import Fraction as F
from functools import lru_cache
from pathlib import Path

ROOT=Path(__file__).resolve().parent
BASIS_HASH="cf5ca4ee22e92b9681d22d66b25faa930ecd4760290db36c539a9fb3c26f359c"
HALF=F(1,2)
SERIAL=itertools.count()


def new():
    return 'm'+str(next(SERIAL))


def atom(kind,*indices):
    return [(F(1),[(kind,tuple(indices))])]


def times(a,b):
    return [(c*d,ts+us) for c,ts in a for d,us in b]


def scale(value,poly):
    return [(value*c,factors) for c,factors in poly]


def diff(poly,axis):
    out=[]
    for c,factors in poly:
        for k,(kind,inds) in enumerate(factors):
            if kind=='U':
                p,q=new(),new()
                replacement=[('U',(inds[0],p)),('U',(inds[1],q)),('D',(p,q,axis))]
                out.append((-c,factors[:k]+replacement+factors[k+1:]))
            else:
                next_kind={'G':'D','D':'DD'}[kind]
                out.append((c,factors[:k]+[(next_kind,inds+(axis,))]+factors[k+1:]))
    return out


def gamma(r,s,t):
    k=new()
    inner=atom('D',s,k,t)+atom('D',t,k,s)+scale(-1,atom('D',s,t,k))
    return scale(HALF,times(atom('U',r,k),inner))


def riemann(r,s,m,n):
    k=new()
    return (diff(gamma(r,n,s),m)+scale(-1,diff(gamma(r,m,s),n))
            +times(gamma(r,m,k),gamma(k,n,s))+scale(-1,times(gamma(r,n,k),gamma(k,m,s))))


def ricci(i,j):
    r=new()
    return riemann(r,i,r,j)


def harmonic(k):
    a,b=new(),new()
    return times(atom('U',a,b),gamma(k,a,b))


def lowered_h(i):
    k=new()
    return times(atom('G',i,k),harmonic(k))


def sym(func,i,j):
    return scale(HALF,func(i,j)+func(j,i))


def gauge_upper(i,j):
    k=new()
    return times(atom('G',i,k),diff(harmonic(k),j))


def gauge_lower(i,j):
    return diff(lowered_h(i),j)


def gauge_cov(i,j):
    k=new()
    return gauge_lower(i,j)+scale(-1,times(gamma(k,i,j),lowered_h(k)))


def families():
    i,j='i','j'
    ric=ricci(i,j)
    a,b=new(),new()
    trace=times(atom('G',i,j),times(atom('U',a,b),ricci(a,b)))
    return {
        'ricci':ric,'metric_scalar_curvature':trace,'einstein':ric+scale(-HALF,trace),
        'reduced_upper_partial':ric+scale(-1,sym(gauge_upper,i,j)),
        'reduced_lower_partial':ric+scale(-1,sym(gauge_lower,i,j)),
        'reduced_covariant':ric+scale(-1,sym(gauge_cov,i,j))
    }


def cancel_metric(c,factors):
    """Apply g_ak g^{kb}=delta_a^b, including a closed delta trace."""
    factors=list(factors)
    while True:
        shared=None
        for i,(kind,lhs) in enumerate(factors):
            if kind!='G':continue
            for j,(tag,rhs) in enumerate(factors):
                if tag!='U':continue
                common=set(lhs)&set(rhs)
                if common:
                    shared=(i,j,lhs,rhs,sorted(common)[0])
                    break
            if shared:break
        if not shared:return c,factors
        i,j,lhs,rhs,link=shared
        x=lhs[1-lhs.index(link)];y=rhs[1-rhs.index(link)]
        factors=[item for h,item in enumerate(factors) if h not in (i,j)]
        if x==y:
            c*=4
        else:
            if y in ('i','j'):x,y=y,x
            factors=[(kind,tuple(x if label==y else label for label in indices)) for kind,indices in factors]


@lru_cache(None)
def slot_perms(family):
    if family=='D2':
        return [p+q for p in ((0,1),(1,0)) for q in ((2,3),(3,2))]
    return [a+b if order==0 else b+a
            for a in ((0,1,2),(1,0,2)) for b in ((3,4,5),(4,3,5)) for order in (0,1)]


def graph_key(family,trace,free,pairs):
    variants=[]
    for perm in slot_perms(family):
        new_slots={a:k for k,a in enumerate(perm)}
        free_new=tuple(new_slots[a] for a in free)
        pairs_new=tuple(sorted(tuple(sorted((new_slots[a],new_slots[b]))) for a,b in pairs))
        variants.append((free_new,pairs_new))
    return family,trace,min(variants)


def factor_key(factors):
    jets=[(tag,idx) for tag,idx in factors if tag in ('D','DD')]
    family='D2' if len(jets)==1 and jets[0][0]=='DD' else 'D1D1'
    assert (family=='D2' or [p[0] for p in jets]==['D','D'])
    slots=[x for _,g in jets for x in g]
    assert len(slots)==len(set(slots))
    indexed={x:i for i,x in enumerate(slots)}
    gs=[inds for kind,inds in factors if kind=='G']
    trace=bool(gs)
    if trace:assert len(gs)==1 and set(gs[0])=={'i','j'}
    free=() if trace else (indexed['i'],indexed['j'])
    pairs=[tuple(indexed[k] for k in inds) for kind,inds in factors if kind=='U']
    return graph_key(family,trace,free,pairs)


def tidy(vec):
    return {k:v for k,v in vec.items() if v}


def directed(poly):
    vec=defaultdict(F)
    for c,factors in poly:
        c,factors=cancel_metric(c,factors)
        vec[factor_key(factors)]+=c
    return tidy(vec)


def library_entry(op):
    family,tr,free,pairs=(op[k] for k in ('family','trace','free','pairs'))
    rows=defaultdict(F)
    for g in (free,free[::-1]):rows[graph_key(family,tr,g,pairs)]+=HALF
    return dict(rows)


def represent(poly,operators):
    target=directed(poly)
    coef={}; reconstruct=defaultdict(F)
    for op in operators:
        column=library_entry(op)
        value=sum(target.get(row,F()) for row in column)
        if value:coef[op['id']]=value
        for key,weight in column.items():reconstruct[key]+=value*weight
    assert tidy(reconstruct)==target
    return coef


def encoded(kind,labels):
    ii=tuple(sorted(labels[:2]))+tuple(sorted(labels[2:]))
    return kind+''.join(map(str,ii))


def normalize(factors):
    repl={'i':'i','j':'j'}
    def name(a):
        if a not in repl:repl[a]=str(len(repl)-2)
        return repl[a]
    return tuple((k,tuple(name(a) for a in indices)) for k,indices in factors)


@lru_cache(5000)
def component_terms(factors,i,j):
    num=len({x for _,idx in factors for x in idx if x not in ('i','j')})
    out=Counter()
    for vals in itertools.product(range(4),repeat=num):
        values=dict(zip(map(str,range(num)),vals));values.update(i=i,j=j)
        mon=tuple(sorted(encoded(kind,[values[k] for k in idx]) for kind,idx in factors))
        out[mon]+=1
    return out


def component(poly,i,j):
    vec=defaultdict(F)
    for c,factors in poly:
        c,factors=cancel_metric(c,factors)
        for mon,count in component_terms(normalize(factors),i,j).items():
            vec[mon]+=c*count
    return tidy(vec)


def op_factors(op,flip):
    length=4 if op['family']=='D2' else 6
    slots=[None]*length; factors=[]
    if op['trace']:factors.append(('G',('i','j')))
    else:
        for k,name in zip(op['free'],('j','i') if flip else ('i','j')):slots[k]=name
    for a,b in op['pairs']:
        c,d=new(),new();slots[a]=c;slots[b]=d;factors.append(('U',(c,d)))
    assert all(slots)
    if length==4:factors.append(('DD',tuple(slots)))
    else:factors.extend([('D',tuple(slots[:3])),('D',tuple(slots[3:]))])
    return factors


def scalar_check(poly,coefficients,ops):
    expansion=[(coef*HALF,op_factors(op,flip)) for op in ops if (coef:=coefficients.get(op['id'])) for flip in (False,True)]
    counts=[];hashes=[]
    for i in range(4):
        for j in range(i,4):
            terms=component(poly,i,j); second=component(expansion,i,j)
            assert terms==second
            counts.append(len(terms))
            packed=json.dumps([[m,str(w)] for m,w in sorted(terms.items())],separators=(',',':')).encode()
            hashes.append(hashlib.sha256(packed).hexdigest())
    return dict(component_nonzero_monomials=counts,component_sum=sum(counts),component_polynomial_sha256=hashes)


def count_typed_components(poly,free_labels):
    """Count scalar monomials for a tensor/connection with unsummed free indices."""
    lookup={}
    signature=defaultdict(F)
    for weight,factors in poly:
        labels={k:j for j,k in enumerate(free_labels)}
        for kind,indices in factors:
            for k in indices:
                if k not in labels: labels[k]=len(labels)
        shape=tuple((kind,tuple(labels[k] for k in indices)) for kind,indices in factors)
        signature[shape]+=weight
    for indices in itertools.product(range(4),repeat=len(free_labels)):
        total=defaultdict(F)
        for shape,weight in signature.items():
            n=max(slot for _,slots in shape for slot in slots)+1-len(free_labels)
            for summed in itertools.product(range(4),repeat=n):
                vals=indices+summed
                monomial=tuple(sorted(encoded(kind,[vals[s] for s in slots]) for kind,slots in shape))
                total[monomial]+=weight
        lookup[''.join(map(str,indices))]=sum(bool(v) for v in total.values())
    return dict(all_ordered_component_nonzero_monomials=lookup,sum_over_ordered_components=sum(lookup.values()))


def abstract():
    # A byte-stable freeze gates the first comparison with geometric expressions.
    blob=(ROOT/'basis.json').read_bytes()
    assert hashlib.sha256(blob).hexdigest()==BASIS_HASH
    ops=json.loads(blob)['operators']; goals=families();result={}
    for name,poly in goals.items():
        coef=represent(poly,ops)
        print(name,{k:str(z) for k,z in coef.items()},flush=True)
        result[name]={'coefficients':{i:str(v) for i,v in coef.items()},'nonzero_library_operators':len(coef),
                      'directed_canonical_residual_terms':0,**scalar_check(poly,coef,ops)}
    return result


def independent_coordinate_evaluation(g,dg,ddg):
    """Direct component loops, with no reference to slot diagrams or symbolic target reduction."""
    import numpy as np
    import sympy as sp
    g=np.vectorize(F,otypes=[object])(g)
    u=np.array(sp.Matrix(g.tolist()).inv().tolist(),dtype=object)
    u=np.vectorize(F,otypes=[object])(u)
    I=range(4)
    def array(n,func):
        x=np.empty((4,)*n,dtype=object)
        for ids in itertools.product(I,repeat=n):
            x[ids]=func(*ids)
        return x
    du=array(3,lambda a,b,k:-sum(u[a,c]*dg[c,d,k]*u[d,b] for c,d in itertools.product(I,repeat=2)))
    lower=array(3,lambda a,b,c:HALF*(dg[a,b,c]+dg[a,c,b]-dg[b,c,a]))
    dlow=array(4,lambda a,b,c,k:HALF*(ddg[a,b,c,k]+ddg[a,c,b,k]-ddg[b,c,a,k]))
    chris=array(3,lambda a,b,c:sum(u[a,e]*lower[e,b,c] for e in I))
    dchr=array(4,lambda a,b,c,k:sum(du[a,e,k]*lower[e,b,c]+u[a,e]*dlow[e,b,c,k] for e in I))
    curv=array(4,lambda r,s,m,n:dchr[r,n,s,m]-dchr[r,m,s,n]+sum(chris[r,m,k]*chris[k,n,s]-chris[r,n,k]*chris[k,m,s] for k in I))
    q=array(2,lambda i,j:sum(curv[r,i,r,j] for r in I))
    R=sum(u[i,j]*q[i,j] for i,j in itertools.product(I,repeat=2))
    H=array(1,lambda k:sum(u[a,b]*chris[k,a,b] for a,b in itertools.product(I,repeat=2)))
    dH=array(2,lambda k,j:sum(du[a,b,j]*chris[k,a,b]+u[a,b]*dchr[k,a,b,j] for a,b in itertools.product(I,repeat=2)))
    h=g@H;upper=g@dH
    partial=array(2,lambda i,j:upper[i,j]+sum(dg[i,k,j]*H[k] for k in I))
    cov=array(2,lambda i,j:partial[i,j]-sum(chris[k,i,j]*h[k] for k in I))
    lowered=array(4,lambda i,j,k,l:sum(g[i,s]*curv[s,j,k,l] for s in I))
    for i,j,k,l in itertools.product(I,repeat=4):
        assert lowered[i,j,k,l]==-lowered[j,i,k,l]==-lowered[i,j,l,k]==lowered[k,l,i,j]
        assert lowered[i,j,k,l]+lowered[i,k,l,j]+lowered[i,l,j,k]==0
    assert np.all(q==q.T)
    ts={'ricci':q,'metric_scalar_curvature':g*R,'einstein':q-HALF*g*R,
      'reduced_upper_partial':q-HALF*(upper+upper.T),'reduced_lower_partial':q-HALF*(partial+partial.T),
      'reduced_covariant':q-HALF*(cov+cov.T)}
    return ts,{'nonzero_christoffel_components':int(np.count_nonzero(chris)),
               'nonzero_riemann_components':int(np.count_nonzero(curv)),
               'riemann_algebraic_symmetries_checked':256,'cyclic_identity_checked':256}


def check_samples(result):
    import sympy as sp
    from jet_numeric import evaluate, flat_jet, general_jet, ROWS
    ops=json.loads((ROOT/'basis.json').read_bytes())['operators'];check={}
    for label,args in [('general_17001',general_jet(17001)),('flat_cubic_17002',flat_jet(17002,3))]:
        g,dg,ddg,_=args
        library=evaluate(ops,g,dg,ddg)
        geometric,stats=independent_coordinate_evaluation(g,dg,ddg)
        if label.startswith('flat'):
            assert stats['nonzero_riemann_components']==0 and stats['nonzero_christoffel_components']>0
        else:
            assert stats['nonzero_riemann_components']>0
        stats['outputs']={}
        for name,values in geometric.items():
            coef=sp.Matrix([sp.Rational(result[name]['coefficients'].get(op['id'],'0')) for op in ops])
            direct=sp.Matrix([values[i,j] for i,j in ROWS])
            delta=direct-library*coef
            assert delta==sp.zeros(10,1)
            stats['outputs'][name]={'values':[str(v) for v in direct],'residual_nonzero':0}
        check[label]=stats
    return check


def main():
    t=time.perf_counter();res=abstract()
    path=ROOT/'theory.json'
    path.write_text(json.dumps(dict(basis_sha256=BASIS_HASH,
        component_order=['00','01','02','03','11','12','13','22','23','33'],targets=res,
        intermediate_counts={
            'christoffel':count_typed_components(gamma('r','s','t'),('r','s','t')),
            'riemann':count_typed_components(riemann('r','s','m','n'),('r','s','m','n'))},
        independent_direct_component_checks=check_samples(res),wall_s=time.perf_counter()-t),indent=2)+'\n')


if __name__=='__main__':main()
