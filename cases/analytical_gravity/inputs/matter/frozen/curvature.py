"""Audit four-dimensional vacuum metric jets with exact rational contractions."""
import argparse
import hashlib
import json
import math
import platform
import time
from collections import Counter, defaultdict
from fractions import Fraction as Q
from itertools import combinations
from pathlib import Path

import numpy as np
import sympy as sp


def rational_tensor(arr):
    """Use one denominator so tensor products and contractions use Python integers."""
    a = np.asarray(arr, dtype=object)
    if any(isinstance(v, (float, np.floating)) for v in a.flat):
        raise TypeError("The geometric audit requires exact rationals.")
    q = tuple(Q(v) for v in a.flat)
    denominator = math.lcm(*(v.denominator for v in q))
    data = np.array([v.numerator * (denominator // v.denominator) for v in q], dtype=object)
    return data.reshape(a.shape), denominator


def reduced(n, d):
    content = math.gcd(d, *(abs(int(x)) for x in n.flat))
    return n // content, d // content


def add(x, y):
    a, da = x
    b, db = y
    d = math.lcm(da, db)
    return reduced(a * (d // da) + b * (d // db), d)


def subtract(x, y):
    return add(x, (-y[0], y[1]))


def contract(x, y, axes):
    return reduced(np.tensordot(x[0], y[0], axes=axes), x[1] * y[1])


def transform_all(x, linear):
    """Apply linear[new, old] independently to every covariant slot of x."""
    z = x
    for slot in range(x[0].ndim):
        n, d = contract(linear, z, ([1], [slot]))
        z = np.moveaxis(n, 0, slot), d
    return z


def inverse(x):
    a, d = x
    return rational_tensor((sp.Matrix(a.tolist()).inv()*d).tolist())


def signature(x):
    # The eigenvalues of a real symmetric matrix are real. For these polynomials
    # Descartes sign variations give the exact positive/negative multiplicities.
    p = sp.Matrix(x[0].tolist()).charpoly().all_coeffs()
    def changes(seq):
        signs = [1 if value > 0 else -1 for value in seq if value]
        return sum(a != b for a, b in zip(signs, signs[1:]))
    pos = changes(p)
    neg = changes([value * (-1)**(len(p)-1-i) for i, value in enumerate(p)])
    return [neg, pos, 4-neg-pos]


def pack(x):
    return np.array([str(Q(int(v),x[1])) for v in x[0].flat],
                    dtype=object).reshape(x[0].shape).tolist()


def nz(x):
    return int(np.count_nonzero(x[0]))


def expected_curvature(sample):
    point = sample["point"]
    def coordinate(index, name):
        return Q(point[name] if isinstance(point,dict) else point[index])
    if sample["spacetime"] == "schwarzschild":
        radius = coordinate(1,"r")
        return 48 / radius**6
    if sample["spacetime"] == "kasner":
        time_coordinate = coordinate(0,"t")
        exponents = [Q(-2,7), Q(3,7), Q(6,7)]
        tidal = sum((p*(p-1))**2 for p in exponents)
        spatial = sum((p*q)**2 for p,q in combinations(exponents,2))
        return 4*(tidal+spatial)/time_coordinate**4
    raise ValueError(sample["spacetime"])


def geometry(sample):
    metric = rational_tensor(sample["g"])
    dg, d1 = rational_tensor(sample["dg"])
    ddg, d2 = rational_tensor(sample["ddg"])
    if metric[0].shape != (4,4) or dg.shape != (4,4,4) or ddg.shape != (4,4,4,4):
        raise ValueError(f"Bad metric jet shape in {sample['id']}")
    assert np.array_equal(metric[0],metric[0].T)
    assert np.array_equal(dg,dg.swapaxes(0,1))
    assert np.array_equal(ddg,ddg.swapaxes(0,1)) and np.array_equal(ddg,ddg.swapaxes(2,3))
    inertia = signature(metric)
    assert inertia == [1,3,0], (sample["id"],inertia)
    u = inverse(metric)
    du = reduced(np.stack([-u[0] @ dg[:,:,k] @ u[0] for k in range(4)],axis=2), u[1]**2*d1)
    lower = reduced(dg+dg.transpose(0,2,1)-dg.transpose(2,0,1),2*d1)
    dlower = reduced(ddg+ddg.transpose(0,2,1,3)-ddg.transpose(2,0,1,3),2*d2)
    gamma = contract(u,lower,([1],[0]))
    du_lower = contract(du,lower,([1],[0]))
    dgamma = add((du_lower[0].transpose(0,2,3,1),du_lower[1]), contract(u,dlower,([1],[0])))
    p,dp = contract(gamma,gamma,([2],[0]))
    p = p.transpose(0,3,1,2)
    rup = add((dgamma[0].swapaxes(2,3)-dgamma[0],dgamma[1]),(p-p.swapaxes(2,3),dp))
    ric = reduced(np.trace(rup[0],axis1=0,axis2=2),rup[1])
    rlow = contract(metric,rup,([1],[0]))
    n = rlow[0]
    assert np.array_equal(n,-n.swapaxes(0,1)) and np.array_equal(n,-n.swapaxes(2,3))
    assert np.array_equal(n,n.transpose(2,3,0,1))
    assert not np.any(n+n.transpose(0,3,1,2)+n.transpose(0,2,3,1))
    raised = transform_all(rlow,u)
    scalar = Q(int(np.sum(rlow[0]*raised[0])),rlow[1]*raised[1])
    target = expected_curvature(sample)
    assert not nz(ric) and scalar==target and target>0, (sample["id"],nz(ric),scalar,target)
    H = contract(gamma,u,([1,2],[0,1]))
    dH = add(contract(dgamma,u,([1,2],[0,1])),contract(gamma,du,([1,2],[0,1])))
    record = dict(id=sample["id"],point_id=sample["point_id"],spacetime=sample["spacetime"],chart=sample["chart"],
                  inertia_negative_positive_zero=inertia,riemann_lower=pack(rlow),riemann_lower_nnz=nz(rlow),
                  ricci=pack(ric),ricci_nnz=nz(ric),kretschmann=str(scalar),analytical_kretschmann=str(target),
                  kretschmann_difference=str(scalar-target),contracted_christoffel=pack(H),
                  derivative_contracted_christoffel=pack(dH),contracted_christoffel_nnz=nz(H),
                  derivative_contracted_christoffel_nnz=nz(dH))
    return record, (metric,rlow,H,dH)


def compare_charts(source, transformed):
    old, (g_old,R_old,H_old,dH_old) = source
    new, (g_new,R_new,H_new,dH_new) = transformed
    assert old['point']==new['point']
    J = rational_tensor(new['J'])
    jt=J[0].T,J[1]
    metric_diff=subtract(transform_all(g_old,jt),g_new)
    curvature_diff=subtract(transform_all(R_old,jt),R_new)
    assert nz(metric_diff)==0 and nz(curvature_diff)==0
    # Compare H as if it transformed as a vector. Its failure measures the
    # inhomogeneous coordinate contribution. Partial H also depends on dJ.
    Hdiff=subtract(H_old,contract(J,H_new,([1],[0])))
    expected_derivative=contract(contract(inverse(J),dH_old,([1],[0])),J,([1],[0]))
    dHdiff=subtract(dH_new,expected_derivative)
    return dict(original=old['id'],mixed=new['id'],point_id=old['point_id'],spacetime=old['spacetime'],
                metric_components_checked=16,metric_pullback_residual_nnz=nz(metric_diff),
                riemann_components_checked=256,riemann_pullback_residual_nnz=nz(curvature_diff),
                H_old_minus_J_H_mixed=pack(Hdiff),H_vector_rule_difference_nnz=nz(Hdiff),
                dH_mixed_minus_inverseJ_dHold_J=pack(dHdiff),dH_linear_law_difference_nnz=nz(dHdiff))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    root=args.output.resolve()
    out=root/'curvature.json'
    if out.exists():
        raise FileExistsError(out)
    records=[]; pairs=[]; files={};start=time.perf_counter()
    for split in ('training','holdout'):
        path=root/(split+'.json')
        raw=path.read_bytes()
        files[path.name]=hashlib.sha256(raw).hexdigest()
        samples=json.loads(raw); buckets=defaultdict(list)
        for s in samples:
            item,metadata=geometry(s)
            records.append(dict(split=split,**item))
            buckets[s['spacetime'],s['point_id']].append((s,metadata))
        for samples_at_point in buckets.values():
            original=[v for v in samples_at_point if v[0]['chart']=='original']
            mixed=[v for v in samples_at_point if v[0]['chart']=='mixed']
            assert len(original)==1 and mixed and len(original)+len(mixed)==len(samples_at_point)
            pairs.extend(dict(split=split,**compare_charts(original[0],m)) for m in mixed)
    grouped={}
    for split in ('training','holdout'):
        for spacetime in ('schwarzschild','kasner'):
            p=[x for x in pairs if (x['split'],x['spacetime'])==(split,spacetime)]
            grouped[split+'_'+spacetime]=dict(chart_pairs=len(p),
                riemann_components_checked=256*len(p),riemann_pullback_residual_nnz=sum(x['riemann_pullback_residual_nnz'] for x in p),
                H_vector_rule_difference_histogram=Counter(x['H_vector_rule_difference_nnz'] for x in p),
                dH_linear_law_difference_histogram=Counter(x['dH_linear_law_difference_nnz'] for x in p))
    result=dict(input_sha256=files,spacetimes={'schwarzschild':'48/r^6 (M=1)','kasner':'4*(sum_i[p_i(p_i-1)]^2+sum_i<j[p_i*p_j]^2)/t^4, p=(-2,3,6)/7'},
                component_conventions={'jacobian':'J[old,new]','riemann_lower':'g_ar R^r_bcd, derivative c minus derivative d',
                     'dH':'dH[a,b]=partial_b H^a; derivative linear-law difference is a coordinate diagnostic'},
                samples=len(records),pairs=len(pairs),groups=grouped,sample_records=records,pair_records=pairs,
                elapsed_seconds=time.perf_counter()-start,host=platform.node())
    with out.open('x') as stream:
        json.dump(result,stream,separators=(',',':'))
        stream.write('\n')
    print(json.dumps({'samples':len(records),'pairs':len(pairs),'seconds':result['elapsed_seconds']}))

if __name__=='__main__':main()
