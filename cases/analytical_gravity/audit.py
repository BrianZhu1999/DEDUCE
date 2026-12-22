"""Package the bases in one coefficient system and certify that all covariance fitting jets are off shell."""
import argparse
import json
import platform
import sys
from fractions import Fraction as Q
from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np
import sympy as sp


def read(path):
    return json.loads(path.read_bytes())


def save(path,value):
    with path.open('x') as f:
        json.dump(value,f,separators=(',',':'))


def main(archive,run,out):
    out.mkdir()
    p3=archive/'matter'
    sys.path.insert(0,str(p3))
    from geometry import direct_curvature,rational_tensor,signature
    previous=run/'relations'
    kernel=read(previous/'kernel12.json')
    groups=('time','mixed','trace','stf')
    data=[v for b in groups for v in kernel[b]]
    library=read(archive/'spatial/formal/library.json')['columns']
    linear=run/'linear'
    cov=read(linear/'covariant.json')
    final=read(run/'divergence/final.json')
    store={'zero_based_731':True,'column_ids':[c['id'] for c in library],
           'original':[[[j,'1']] for j in range(len(library))], 'observed':data,
           'four_dimensional_linear':cov['basis731'],'general_covariance':cov['basis731'],
           'divergence_free_geometry_normalized':[final['coeff731']]}
    for label in ('original','observed','four_dimensional_linear','general_covariance','divergence_free_geometry_normalized'):
        cols=store[label]
        if label=='original':
            assert len(library)==731 and cols==[[[i,'1']] for i in range(731)]
            continue
        m=sp.zeros(731,len(cols))
        for j,column in enumerate(cols):
            for i,v in column:m[i,j]=sp.Rational(v)
        assert m.rank()==len(cols)
    save(out/'bases.json',store)
    records=read(linear/'linear_constraints.json')['records']
    A=sp.Matrix([r for case in records for r in case['difference']]).applyfunc(sp.Rational)
    cols=list(A.rref()[1]); rows=list(A[:,cols].T.rref()[1])
    minor=A[rows,cols].det()
    assert minor and len(rows)==len(cols)
    points={p.stem:read(p) for p in sorted(linear.glob('linear_sample_*.json'))}
    for d in read(linear/'independent_maps.json')['records']:
        points[str(d['seed'])]=d['field']
    examples={}
    for name,f in points.items():
        g,dg,ddg=(rational_tensor(f[k]) for k in ('g','dg','ddg'))
        assert signature(g)==[1,3,0]
        _,ric,scalar,_=direct_curvature(g,dg,ddg)
        metric=np.vectorize(Q,otypes=[object])(f['g'])
        stress=np.vectorize(Q,otypes=[object])(f['T'])
        E=ric[0]*Q(1,int(ric[1]))-scalar*metric/2+metric/100-Q(3,2)*stress
        entries=[E[i,j] for i,j in combinations_with_replacement(range(4),2)]
        assert any(entries)
        examples[name]={'signature_minus_plus_zero':[1,3,0],'E':list(map(str,entries))}
    save(out/'rank_and_offshell.json',{'row_order':'stored transform, then stored component', 'minor_indices_zero_based':[rows,cols],
         'minor_determinant':str(minor),'rank':len(cols),'general_metric_samples':examples})


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for field in ('archive','run','out'):
        ap.add_argument('--'+field,type=Path,required=True)
    args=ap.parse_args()
    main(args.archive,args.run,args.out)
