"""Independent curvature and stress-energy audit for the matter-phase metric jets."""
import argparse
import hashlib
import json
import platform
from collections import defaultdict
from fractions import Fraction as F
from pathlib import Path

import numpy as np

from frozen.curvature import (
    add, contract, inverse, nz, pack, rational_tensor, reduced,
    signature, subtract, transform_all,
)


COSMOLOGICAL_CONSTANT = F(1,100)
COUPLING = F(3,2)


def canonical_axes(array, labels):
    """Relabel the four source array axes into the order (a,b,c,d)."""
    return array.transpose(tuple(labels.index(k) for k in "abcd"))


def inner(x,y):
    return F(int(np.sum(x[0]*y[0])), x[1]*y[1])


def direct_curvature(g, dg, ddg):
    """Lower-index Riemann from second metric derivatives and products of first-kind symbols."""
    u=inverse(g)
    D,d1=dg
    E,d2=ddg
    connection_lower = reduced(D + D.transpose(0,2,1) - D.transpose(2,0,1), 2*d1)
    connection_upper = contract(u,connection_lower,([1],[0]))
    # 2R_abcd contains +g_ad,bc +g_bc,ad -g_ac,bd -g_bd,ac.
    second = reduced(canonical_axes(E,"adbc")+canonical_axes(E,"bcad")
                     -canonical_axes(E,"acbd")-canonical_axes(E,"bdac"),2*d2)
    # Contract Gamma_ebc Gamma^e_ad. The antisymmetric difference exchanges c,d.
    paired,den=contract(connection_lower,connection_upper,([0],[0]))
    product=canonical_axes(paired,"bcad")
    rlow=add(second,(product-product.swapaxes(2,3),den))
    r=rlow[0]
    assert np.array_equal(r,-r.swapaxes(0,1)) and np.array_equal(r,-r.swapaxes(2,3))
    assert np.array_equal(r,r.transpose(2,3,0,1))
    assert not np.any(r+r.transpose(0,3,1,2)+r.transpose(0,2,3,1))
    ric=contract(u,rlow,([0,1],[0,2]))
    assert np.array_equal(ric[0],ric[0].T)
    return rlow,ric,inner(u,ric),inner(rlow,transform_all(rlow,u))


def scale(t, value):
    return reduced(t[0]*value.numerator,t[1]*value.denominator)


def reference(sample,g):
    """Analytical curvature for the static exterior or k=0 cosmology in the scale-factor chart."""
    lam=COSMOLOGICAL_CONSTANT
    space=sample['spacetime']
    point=sample['point']
    if space=='sds':
        r=F(point[1])
        return F(0),F(0),4*lam,48/r**6 + F(8,3)*lam**2,scale(g,lam)
    n={'dust':3,'radiation':4}[space]
    a=F(point[0])
    rho=1/a**n
    p=F(n-3,3)*rho
    h2=(COUPLING*rho+lam)/3
    acceleration=h2 - n*COUPLING*rho/6  # a_ddot/a=H² + a/2 d(H²)/da.
    scalar=6*(acceleration+h2)
    square=12*(acceleration**2+h2**2)
    native=np.diag([-3*acceleration/(a*a*h2)]+[(acceleration+2*h2)*a*a]*3)
    jac=rational_tensor(sample['J'])
    native_in_chart=transform_all(rational_tensor(native),(jac[0].T,jac[1]))
    return rho,p,scalar,square,native_in_chart


def matter_audit(sample,g,T,expected_density,expected_pressure):
    rho,p=F(sample['rho']),F(sample['p'])
    assert rho==expected_density and p==expected_pressure
    u=inverse(g)
    t=contract(u,T,([1],[0]))
    trace=F(int(np.trace(t[0])),t[1])
    square=F(int(np.trace(t[0]@t[0])),t[1]**2)
    assert trace==-rho+3*p and square==rho**2+3*p**2
    # Transport the native comoving time direction, without choosing a square root.
    jinv=inverse(rational_tensor(sample['J']))
    time_vec=(jinv[0][:,0],jinv[1])
    cov=contract(g,time_vec,([1],[0]))
    norm=inner(cov,time_vec)
    assert norm<0
    density=inner(contract(T,time_vec,([1],[0])),time_vec)/(-norm)
    iso=(trace+density)/3
    unit_dyad=scale((np.outer(cov[0],cov[0]),cov[1]**2),-1/norm)
    rebuilt=add(scale(unit_dyad,rho+p),scale(g,p))
    assert density==rho and iso==p and nz(subtract(T,rebuilt))==0
    return dict(rho=str(rho),p=str(p),T_trace=str(trace),T_square=str(square),
                measured_comoving_density=str(density),measured_isotropic_pressure=str(iso),
                perfect_fluid_full_tensor_residual_nnz=0)


def calculate(sample):
    g,dg,ddg,T=[rational_tensor(sample[k]) for k in ('g','dg','ddg','T')]
    assert g[0].shape==T[0].shape==(4,4) and dg[0].shape==(4,4,4) and ddg[0].shape==(4,4,4,4)
    assert np.array_equal(g[0],g[0].T) and np.array_equal(T[0],T[0].T)
    assert np.array_equal(dg[0],dg[0].swapaxes(0,1))
    assert np.array_equal(ddg[0],ddg[0].swapaxes(0,1)) and np.array_equal(ddg[0],ddg[0].swapaxes(2,3))
    inertia=signature(g)
    assert inertia==[1,3,0]
    rlow,ric,R,K=direct_curvature(g,dg,ddg)
    density,pressure,expected_R,expected_K,expected_ric=reference(sample,g)
    assert R==expected_R and K==expected_K and K>0 and nz(subtract(ric,expected_ric))==0, sample['id']
    matter=matter_audit(sample,g,T,density,pressure)
    if sample['spacetime']=='sds':
        assert nz(T)==0
    if sample['spacetime']=='radiation':
        assert nz(T)>0 and matter['T_trace']=='0'
    data=dict(id=sample['id'],point_id=sample['point_id'],spacetime=sample['spacetime'],chart=sample['chart'],
              point=sample['point'],inertia_negative_positive_zero=inertia,riemann_lower=pack(rlow),
              riemann_lower_nnz=nz(rlow),ricci=pack(ric),ricci_nnz=nz(ric),ricci_scalar=str(R),
              kretschmann=str(K),analytic_ricci_scalar=str(expected_R),analytic_kretschmann=str(expected_K),
              analytic_ricci_tensor_residual_nnz=0,T=pack(T),T_nnz=nz(T),**matter)
    return data,dict(g=g,riemann=rlow,ricci=ric,T=T)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    root=args.output.resolve(); output=root/'geometry.json'
    if output.exists():
        raise FileExistsError(output)
    rows=[];pairs=[];hashes={};ranges=defaultdict(lambda:defaultdict(list))
    for split in ('training','holdout'):
        path=root/(split+'.json'); raw=path.read_bytes()
        hashes[path.name]=hashlib.sha256(raw).hexdigest()
        groups=defaultdict(dict)
        for sample in json.loads(raw):
            result,tensors=calculate(sample)
            rows.append(dict(split=split,**result))
            bychart=groups[sample['spacetime'],sample['point_id']]
            assert sample['chart'] not in bychart
            bychart[sample['chart']]=(sample,tensors)
            for k in ['T_trace','rho','p','ricci_scalar','kretschmann']:
                ranges[(split,sample['spacetime'])][k].append(F(result[k]))
        for (space,point),data in groups.items():
            a,old=data['original'];b,new=data['mixed']
            assert set(data)=={'original','mixed'} and a['point']==b['point']
            j=rational_tensor(b['J']);jt=j[0].T,j[1]
            errors={name:nz(subtract(transform_all(old[name],jt),new[name])) for name in old}
            assert not any(errors.values())
            pairs.append(dict(split=split,spacetime=space,point_id=point,original=a['id'],mixed=b['id'],
                         sizes=dict(g=16,riemann=256,ricci=16,T=16),residual_nnz=errors))
    summaries={}
    for (split,space),stats in ranges.items():
        summaries[split+'_'+space]={k:[str(t) for t in sorted(set(v))] for k,v in stats.items()}
    for split in ('training','holdout'):
        tr=ranges[(split,'dust')]['T_trace']
        assert len(set(tr))>1 and all(t<0 for t in tr)
    doc=dict(input_sha256=hashes,samples=len(rows),pairs=len(pairs),groups=summaries,
             sample_records=rows,pair_records=pairs,source_notes={
             'signature_order':'negative,positive,zero',
             'sds':'M=1; Lambda=1/100; R=4*Lambda; K=48*M^2/r^6+8*Lambda^2/3',
             'flrw':'k=0; physical proper time tau; time coordinate a; B=H^2=(chi*rho+Lambda)/3; A=(d^2a/dtau^2)/a=B+(a/2)*dB/da; R=6*(A+B); K=12*(A^2+B^2)',
             'matter':'rho0=1 at a=1; rho=a^(-n), p=(n-3)*rho/3, n in {3,4}; constant chi=3/2; T trace=-rho+3p',
             'riemann':'R_abcd=g_ae R^e_bcd with derivative c minus derivative d'})
    with output.open('x') as f:
        json.dump(doc,f,separators=(',',':'));f.write('\n')
    print(json.dumps(dict(samples=len(rows),pairs=len(pairs),pullback_components=304*len(pairs))))

if __name__=='__main__':
    main()
