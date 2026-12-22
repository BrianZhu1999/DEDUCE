"""Evaluate the frozen 731-column equation on archived physical charts and independent metric jets."""
import argparse
import gzip
import hashlib
import json
import math
import platform
import resource
import sys
from collections import defaultdict
from fractions import Fraction as Q
from itertools import combinations_with_replacement
from pathlib import Path
from time import perf_counter

import numpy as np


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def packed(array):
    return np.vectorize(str, otypes=[str])(array).tolist()


def component_tensor(values, pairs):
    result = np.empty((4, 4),dtype=object)
    for value, (i,j) in zip(values,pairs,strict=True):
        result[i,j] = result[j,i] = value
    return result


def archive_and_validate(args):
    start = perf_counter()
    args.out.mkdir()
    p3 = args.archive/"matter"
    p4 = args.archive/"spatial"
    p2 = args.archive/"vacuum"
    sys.path[:0] = [str(p4),str(p3)]
    from lower import PolynomialTable
    from verify import rational_seed
    from frozen.coordinates import pullback, coordinate_map
    from geometry import direct_curvature, rational_tensor, signature

    table = PolynomialTable(p4/"formal")
    final = read(args.final)
    sparse = [(i,Q(v)) for i,v in final["coeff731"]]
    assert len(set(i for i,v in sparse))==len(sparse) and all(0<=i<731 and v for i,v in sparse)
    den = math.lcm(*(v.denominator for i,v in sparse))
    weights = [(i,int(v*den)) for i,v in sparse]
    native = list(map(Q,final["coeff24"]))
    pairs = list(combinations_with_replacement(range(4),2))
    paths = [p3/'formal/holdout.json',p4/'external/new_charts.json',
             p2/'formal/holdout.json',p2/'formal/training.json']
    train_records = [p3/'formal/training.json',args.archive/'matter/additional/new_charts.json']
    physical_train_keys = {(r['spacetime'],tuple(r['point'])) for path in train_records for r in read(path)}
    inputs = [args.final,*paths,*train_records,p4/'lower.py',p4/'verify.py',
              p4/'frozen/jet_numeric.py',p3/'geometry.py',p3/'frozen/curvature.py',
              p3/'frozen/coordinates.py',p4/'formal/library.json',p4/'formal/poly_terms.json.gz']
    hashes = {str(path):sha(path) for path in inputs}

    def evaluate(record):
        mat, common = table.exact_physical(record)
        return [Q(sum(row[i]*c for i,c in weights),common*den) for row in mat]

    summary = {}
    with (args.out/'physical.jsonl').open('x') as output:
        for path,group,vacuum in zip(paths,('matter_holdout','additional_holdout','zero_lambda_holdout','zero_lambda_development'),(False,False,True,True)):
            counts = defaultdict(int)
            points = set()
            zero = 0
            components = 0
            max_res = Q(0)
            for r in read(path):
                points.add((r['spacetime'],tuple(r['point'])))
                sample = dict(r)
                if vacuum:
                    sample['T'] = [[0]*4 for _ in range(4)]
                values = evaluate(sample)
                if vacuum:
                    assert values == [native[21]*Q(sample['g'][i][j]) for i,j in pairs]
                zero += int(not any(values))
                components += sum(bool(x) for x in values)
                counts[r['spacetime']] += 1
                max_res = max(max_res,*map(abs,values))
                output.write(json.dumps({'id':r['id'],'group':group,'spacetime':r['spacetime'],
                                         'residuals':list(map(str,values))})+'\n')
            if not vacuum:
                assert points.isdisjoint(physical_train_keys) and zero==sum(counts.values())
            summary[group]={'by_spacetime':dict(counts),'number_of_points':len(points),'all_components_zero':zero,
                            'nonzero_components':components,'max_absolute_component':str(max_res)}

    # This additional comparison starts from the final normalized equation in the original 731 coordinates.
    # The direct curvature evaluator consumes metric jets and implements the definitions independently.
    charts = []
    for seed in (661103,661111):
        source = rational_seed(seed)
        g,dg,ddg,T = (source[k] for k in ('g','dg','ddg','T'))
        assert signature(rational_tensor(g)) == [1,3,0]
        raw = component_tensor(evaluate(source),pairs)
        assert np.any(raw)
        _,ri,scalar,_ = direct_curvature(*(rational_tensor(x) for x in (g,dg,ddg)))
        ric = np.asarray(ri[0],dtype=object)*Q(1,int(ri[1]))
        expected = ric - scalar*g/2 + Q(1,100)*g - Q(3,2)*T
        assert np.array_equal(raw,expected)
        J,H,U,terms = coordinate_map('holdout',seed+911)
        for name, second,third in [('linear',0*H,0*U),('nonlinear',H,U)]:
            transformed = pullback(g,dg,ddg,J,second,third)
            y = component_tensor(evaluate(dict(zip(('g','dg','ddg','T'),(*transformed,J.T@T@J)))),pairs)
            back = J.T@raw@J
            assert np.array_equal(y,back)
            _,ri2,r2,_ = direct_curvature(*(rational_tensor(x) for x in transformed))
            t2=J.T@T@J
            ref2=np.asarray(ri2[0],dtype=object)*Q(1,int(ri2[1]))-r2*transformed[0]/2+Q(1,100)*transformed[0]-Q(3,2)*t2
            assert np.array_equal(y,ref2)
            charts.append({'seed':seed,'map_seed':seed+911,'map_type':name,'J':packed(J),
                           'polynomial_terms':terms if name=='nonlinear' else [],'field_at_source':packed(raw),
                           'evaluation_after_pullback':packed(y),'pullback_of_evaluation':packed(back),
                           'difference':packed(y-back),'difference_from_independent_geometry':packed(y-ref2)})
    (args.out/'general_transform.json').write_text(json.dumps(charts,indent=2))
    assert all(sha(Path(key))==value for key,value in hashes.items())
    (args.out/'receipt.json').write_text(json.dumps({'physical':summary,'independent_general_transforms':len(charts),
         'component_order':pairs,'inputs_sha256':hashes,'source_sha256':sha(Path(__file__)),
         'elapsed_s':perf_counter()-start,'rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
         'host':platform.node()},indent=2))
    print(json.dumps(summary),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--archive',type=Path,default=Path(__file__).resolve().parent / 'inputs')
    ap.add_argument('--final',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    archive_and_validate(ap.parse_args())
