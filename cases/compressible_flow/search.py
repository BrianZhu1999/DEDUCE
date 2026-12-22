"""Backward elimination with exact constraints in the affine operator basis."""
import itertools
import math
from collections import Counter
from fractions import Fraction

import numpy as np
from scipy import linalg, sparse

P = 279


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
    """Insert row into the exact reduced affine constraints; None denotes inconsistency."""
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


def exact_theta(system,free,values):
    out=[Fraction(1)]+[Fraction(0)]*P
    for k,v in zip(free,values):
        out[k] = Fraction(float(v))
    for k,row in system.items():
        out[k]=-sum((coef*out[j] for j,coef in row.items() if j!=k), Fraction())/row[k]
    return out


def basis(system):
    free=sorted(set(range(1,P+1))-system.keys())
    indices={f:i for i,f in enumerate(free)}
    mat=np.zeros((P+1,len(free)))
    offset=np.zeros(P+1)
    offset[0]=1.
    for j in free:
        mat[j,indices[j]]=1.
    for k,row in system.items():
        offset[k]=-row.get(0,0)/row[k]
        for j,v in row.items():
            if j not in (0,k):
                mat[k,indices[j]]=-v/row[k]
    return free,offset,mat


class TrainingSearch:
    def __init__(self, operators, X, y):
        labels = operators["jet_labels"]
        expansion = operators["expanded_exact"]
        coordinates = operators["expanded_rows"]
        self.unique=[]
        self.groups=[]
        self.classes=[]
        self.inverse=[]
        self.weights=[]
        self.outputs=[]
        ids={}
        for packed,(eq,mon) in zip(expansion,coordinates,strict=True):
            denom=math.lcm(*(d for _,_,d in packed))
            row=primitive({k:n*(denom//d) for k,n,d in packed})
            key=tuple(sorted(row.items()))
            if key not in ids:
                ids[key]=len(ids)
                self.unique.append(row)
                self.classes.append(set())
            idx=ids[key]
            orders=[len(labels[m][1]) for m in mon]
            self.classes[idx].add((sum(orders),len(mon)))
            self.inverse.append(idx)
            self.outputs.append(eq)
            # Count a repeated factor as one power node with its exponent.
            counts = Counter(mon)
            self.weights.append(len(counts)-1 + sum(
                1 + bool(labels[m][1]) + 2*(power > 1)
                for m,power in counts.items()))
        self.groups=np.bincount(self.inverse)
        self.inverse=np.asarray(self.inverse)
        self.outputs=np.asarray(self.outputs)
        self.weights=np.asarray(self.weights)
        rr,cc,v=zip(*[(i,k,x) for i,row in enumerate(self.unique) for k,x in row.items()])
        self.forms=sparse.csr_matrix((v,(rr,cc)),shape=(len(self.unique),P+1),dtype=float)
        self.records=[]
        self.ids={}
        self.seeds=[]
        self.transitions=[]
        self.stats=Counter()
        if X.ndim != 2 or X.shape[1] != P or len(X) <= P or y.shape != (len(X),):
            raise ValueError('Invalid weak design for flow fitting')
        qr=linalg.qr(np.column_stack((X,y)),mode='r',check_finite=True)[0][:P+1]
        self.X=qr[:,:P]
        self.y=qr[:,P]
        self.cutoff=np.finfo(float).eps*max(X.shape)

    def seed(self,derivative_limit,degree1,degree2):
        forbidden=[i for i,cases in enumerate(self.classes)
                   if any(order>derivative_limit or
                          degree>(degree1 if order<=1 else degree2)
                          for order,degree in cases)]
        system={}
        for i in forbidden:
            system=impose(system,self.unique[i])
            if system is None:
                return None
        return system

    def fit(self,system,label,rank_choices=False):
        key=signature(system)
        old=self.ids.get(key)
        if old is not None and not rank_choices:
            return old,None
        free,offset,B=basis(system)
        rhs=self.y-self.X@offset[1:]
        if free:
            design=self.X@B[1:]
            scale=np.linalg.norm(design,axis=0)
            scale[scale==0]=1.
            self.stats['actual_training_svd_fits']+=1
            U,s,Vh=linalg.svd(design/scale,full_matrices=False,check_finite=False)
            rank=int(np.sum(s>s[0]*self.cutoff))
            v=Vh[:rank].T/scale[:,None]
            z=v@((U[:,:rank].T@rhs)/s[:rank])
        else:
            rank=0
            z=np.empty(0)
        if old is None:
            coeff=exact_theta(system,free,z)
            ints_d=math.lcm(*(x.denominator for x in coeff))
            ints=[x.numerator*(ints_d//x.denominator) for x in coeff]
            nz=np.array([sum(x*ints[k] for k,x in row.items())!=0 for row in self.unique])
            active=nz[self.inverse]
            per_output=np.bincount(self.outputs[active],minlength=5)
            nodes=int(np.sum(self.weights[active])+sum(max(0,int(vv)-1) for vv in per_output))
            coeff_float=np.array([float(t) for t in coeff[1:]])
            nterm=int(np.sum(active))
            rec={'id':len(self.records),'origin':label,'free':len(free),'numeric_rank':rank,
                 'expanded_nonzero':nterm,'expanded_by_output':per_output.tolist(),
                 'complexity':[nodes,nterm,len(free),int(nterm>0)],
                 'training_l2':float(np.linalg.norm(self.X@coeff_float-self.y)),
                 'free_indices':free,'theta_exact':[str(vv) for vv in coeff[1:]],'constraints_pivots':list(sorted(system))}
            old=rec['id']
            self.records.append(rec)
            self.ids[key]=old
        if not rank_choices or not free:
            return old,None
        sensitivities=self.forms@B
        current=self.forms@(offset+B@z)
        curvature=np.sum(((sensitivities@v)/s[:rank])**2,axis=1)
        if rank<len(free):
            unresolved=np.linalg.norm((sensitivities/scale)@Vh[rank:].T,axis=1)
            # Any active null design direction permits the equality at zero training cost.
            curvature[unresolved>1.e-12*np.maximum(1.,np.linalg.norm(sensitivities/scale,axis=1))]=np.inf
        movable=np.max(np.abs(sensitivities),axis=1)>1.e-12
        indices=np.flatnonzero(movable)
        penalties=current[indices]**2 / np.maximum(curvature[indices],np.finfo(float).tiny)
        return old,(indices,penalties)

    def train(self):
        budget={'unique_training_fits':3600,'seed_paths':132,'additional_neighbors':900}
        seeds={}
        for d in (1,2,3):
            for a,b in itertools.product((1,2,3,4,5,100),repeat=2):
                region=self.seed(d,a,b)
                self.seeds.append([d,a,b,None if region is None else P-len(region)])
                if region is not None:
                    seeds.setdefault(signature(region),(region,[d,a,b]))
        followed=set()
        neighbors=[]
        schedules=sorted(seeds.values(),key=lambda s:(P-len(s[0]),s[1]))
        for start,label in schedules:
            for weighted in ([True,False] if P-len(start)<=24 else [True]):
                if self.stats['paths']>=budget['seed_paths']: break
                self.stats['paths']+=1
                system=start
                while len(self.records)<budget['unique_training_fits']-budget['additional_neighbors']:
                    pathkey=(signature(system),weighted)
                    if pathkey in followed: break
                    followed.add(pathkey)
                    idx,props=self.fit(system,{'seed':label,'weighted':weighted},True)
                    if props is None: break
                    indices,loss=props
                    if weighted: loss=loss/self.groups[indices]
                    ordering=indices[np.lexsort((indices,loss))]
                    d=P-len(system)
                    remove=math.ceil(d/6) if d>24 else 1
                    if 2<=d<=12:
                        variants=set()
                        for i in ordering:
                            alt=impose(system,self.unique[i])
                            if alt is None or len(alt)==len(system): continue
                            k=signature(alt)
                            if k in variants: continue
                            variants.add(k)
                            if len(variants)>1: neighbors.append((alt,idx,int(i)))
                            if len(variants)==3: break
                    next_system=system
                    adopted=[]
                    for i in ordering:
                        trial=impose(next_system,self.unique[i])
                        if trial is None:
                            self.stats['infeasible_deletions']+=1
                            continue
                        if len(trial)>len(next_system):
                            adopted.append(int(i))
                            next_system=trial
                        if len(adopted)==remove: break
                    if not adopted: break
                    self.transitions.append([idx,adopted])
                    system=next_system
        for alt,parent,i in neighbors:
            if self.stats['neighbors']>=budget['additional_neighbors'] or len(self.records)>=budget['unique_training_fits']: break
            if signature(alt) not in self.ids:
                self.fit(alt,{'neighbor_of':parent,'delete_row_group':i})
                self.stats['neighbors']+=1
        self.stats['seed_unique']=len(seeds)
        self.stats['distinct_free_models']=sum(r['free']>0 for r in self.records)
        self.stats['zero_parameter_evaluations']=sum(r['free']==0 for r in self.records)
        return self.records
