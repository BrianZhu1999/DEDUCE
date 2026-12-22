"""Evaluate a frozen component polynomial library, and exhibit nonzero minors over a prime field."""
import argparse
import gzip
import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np
import sympy as sp
from scipy.sparse import coo_matrix

P=65521
BASE_SEED=440190
BLOCK_ROWS={'time':[0],'mixed':[1,2,3],'trace':[4],'stf':[4,5,6,7,8]}
FAMILIES=('D2','D1D1','g','T','gTrT')


def read(path):
    return json.loads(path.read_bytes())


def save(path,data):
    with path.open('x') as fp:
        json.dump(data,fp,separators=(',',':'))


def sample(seed):
    rng=np.random.default_rng(seed)
    while True:
        L=rng.integers(-6,7,(4,4),dtype=np.int64)
        if int(sp.Matrix(L.tolist()).det())%P:
            break
    diag=[-2,3,5,7]
    g=L.T@np.diag(diag)@L
    U=np.array(sp.Matrix(g.tolist()).inv_mod(P).tolist(),dtype=np.int64)
    return dict(g=g,gi=U), rng


def mod_pivots(entries):
    A=np.asarray(entries,dtype=np.int64).copy()%P
    order=list(range(len(A)))
    pivot_cols=[]
    r=0
    for j in range(A.shape[1]):
        if r==len(A):
            break
        idx=np.flatnonzero(A[r:,j])
        if not len(idx):
            continue
        i=r+int(idx[0])
        A[[i,r]]=A[[r,i]]
        order[r],order[i]=order[i],order[r]
        pivot_cols.append(j)
        tail=A[r,j:]*pow(int(A[r,j]),-1,P)%P
        factors=A[r+1:,j].copy()
        A[r+1:,j:]=(A[r+1:,j:]-factors[:,None]*tail)%P
        r+=1
    return pivot_cols,order[:r]


class PolynomialTable:
    def __init__(self,out):
        with gzip.open(out/'poly_terms.json.gz','rt') as fp:
            polys=json.load(fp)
        self.atoms=polys['atoms']
        self.mons=polys['monomials']
        self.terms=polys['columns']
        self.columns=read(out/'library.json')['columns']
        assert len(self.columns)==len(self.terms)
        n=len(self.atoms)
        width=max(map(len,self.mons))
        self.indices=np.full((len(self.mons),width),n,dtype=np.int32)
        for i,mon in enumerate(self.mons):
            self.indices[i,:len(mon)]=mon
        rows,cols,weights=[],[],[]
        for j,terms in enumerate(self.terms):
            for r,m,num,den in terms:
                rows.append(j*10+r)
                cols.append(m)
                weights.append((int(num)*pow(int(den),-1,P))%P)
        self.csr=coo_matrix((np.asarray(weights,dtype=np.int64),(rows,cols)),
                            shape=(10*len(self.columns),len(self.mons))).tocsr()
        self.block_cols={b:[j for j,c in enumerate(self.columns) if c['block']==b] for b in BLOCK_ROWS}

    def modular(self,seeds):
        values=np.ones((len(self.atoms)+1,len(seeds)),dtype=np.int64)
        for k,seed in enumerate(seeds):
            arrays,rng=sample(seed)
            for i,atom in enumerate(self.atoms):
                tag=atom['kind']
                values[i,k]=(arrays[tag][tuple(atom['idx'])] if tag in arrays else rng.integers(-113,114))%P
        prods=np.ones((len(self.mons),len(seeds)),dtype=np.int64)
        for slots in self.indices.T:
            prods=(prods*values[slots])%P
        # Each sparse row sums integer terms below signed 64-bit range.
        assert int(max(np.diff(self.csr.indptr),default=0))*P*P<2**63
        evaluated=(self.csr@prods)%P
        return evaluated.reshape(len(self.columns),10,len(seeds)).transpose(2,1,0)

    def exact_physical(self,rec):
        arrays={t:np.asarray(rec[t],dtype=object) for t in ('g','T','dg','ddg')}
        arrays['gi']=np.array(sp.Matrix(arrays['g'].tolist()).applyfunc(sp.Rational).inv().tolist(),dtype=object)
        values=[Fraction(str(arrays[a['kind']][tuple(a['idx'])])) for a in self.atoms]
        products=[math.prod(values[i] for i in m) for m in self.mons]
        multiplier=math.lcm(*(v.denominator for v in products))
        nums=[int(v*multiplier) for v in products]
        coeff_scale=math.lcm(*(int(den) for col in self.terms for _,_,_,den in col))
        matrix=[[0]*len(self.columns) for _ in range(10)]
        for j,terms in enumerate(self.terms):
            for r,m,num,den in terms:
                matrix[r][j]+=nums[m]*(coeff_scale//den)*num
        return matrix,multiplier*coeff_scale


def main(out,pilot):
    T=PolynomialTable(out)
    count=3 if pilot else max(map(len,T.block_cols.values()))+12
    blocks={b:[] for b in BLOCK_ROWS}
    for n in range(0,count,8):
        mats=T.modular(range(BASE_SEED+n,BASE_SEED+min(n+8,count)))
        for b,rows in BLOCK_ROWS.items():
            cols=T.block_cols[b]
            blocks[b].append(mats[:,rows,:][:,:,cols].reshape(-1,len(cols)))
    info={}
    for b,parts in blocks.items():
        A=np.vstack(parts)
        cols=T.block_cols[b]
        piv,rows=mod_pivots(A)
        info[b]=dict(rank=len(piv),pivot_columns=[cols[k] for k in piv],pivot_rows=rows,
                     columns=cols,per_family={})
        for family in FAMILIES:
            selected=[j for j,c in enumerate(cols) if T.columns[c]['family']==family]
            info[b]['per_family'][family]=len(mod_pivots(A[:,selected])[0]) if selected else 0
        blocks[b]=A.astype(np.uint16)
    np.savez_compressed(out/'general_modular_blocks.npz',**blocks)
    save(out/'lower.json',dict(rank=sum(w['rank'] for w in info.values()),blocks=info,sample_count=count,
         prime=P,base_seed=BASE_SEED,row_components=BLOCK_ROWS,signature='L.T diag(-2,3,5,7) L',
         random_jets='PCG64; one independent integer per canonical symmetric atom, in archived atom order',
         block_row_order='sample-major with listed component order'))
    print(count,{b:i['rank'] for b,i in info.items()},flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--pilot',action='store_true')
    args=parser.parse_args()
    main(args.output,args.pilot)
