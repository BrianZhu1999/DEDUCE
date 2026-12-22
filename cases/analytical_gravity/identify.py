"""Identify frozen off-shell tensor relations against curvature expanded from its definition."""
import argparse
import gzip
import hashlib
import itertools
import json
import platform
import resource
import sys
import time
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

import sympy as sp


def load(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def strings(matrix):
    return [[str(x) for x in row] for row in matrix.tolist()]


def sparse731(raw):
    column = sp.zeros(731, 1)
    for i, value in raw:
        if not (0 <= i < 731) or column[i] or not sp.Rational(value):
            raise ValueError(f'invalid coefficient {i}, {value}')
        column[i] = sp.Rational(value)
    return column


def embedding(paths):
    meta = load(paths['embedding'])
    rows = [s for s in paths['matrix_market'].read_text().splitlines() if s and not s.startswith('%')]
    dims = tuple(map(int, rows[0].split()))
    if dims[:2] != (731, 24) or dims[2] != len(rows)-1:
        raise ArithmeticError(dims)
    M = sp.zeros(*dims[:2])
    encoded = sp.zeros(*dims[:2])
    for entry in rows[1:]:
        i, j, n = map(int,entry.split())
        M[i-1,j-1] = sp.Rational(n, 2)
    for j, column in enumerate(meta['columns']):
        for i, n, d in column:
            encoded[i,j] = sp.Rational(n, d)
    assert M == encoded
    return M, meta['source_ids']


def canonical_pieces(direct, path, ids, archived):
    ops = load(path)['operators']
    assert ids == [o['id'] for o in ops] + ['g','T','gTrT']
    raw = direct.families()
    primitive = sp.zeros(24, 5)
    for k, family in enumerate(('ricci','metric_scalar_curvature')):
        weights = direct.represent(raw[family], ops)
        assert {tag:str(v) for tag,v in weights.items()} == archived[family]['coefficients']
        for tag,value in weights.items():
            primitive[ids.index(tag),k] = value
    primitive[-3:,-3:] = sp.eye(3)
    direct_polys = [raw['ricci'], raw['metric_scalar_curvature'], direct.atom('G','i','j'), direct.atom('T','i','j'),
                    direct.times(direct.atom('G','i','j'), direct.times(direct.atom('U','p','q'),direct.atom('T','p','q')))]
    return primitive, direct_polys


def component_identity(raw_path, direct, polys, coeff):
    with gzip.open(raw_path, 'rt') as stream:
        raw = json.load(stream)
    tag = {'g':'G','gi':'U','dg':'D','ddg':'DD','T':'T'}
    atoms = [direct.encoded(tag[a['kind']],a['idx']) for a in raw['atoms']]
    monomials = [tuple(sorted(atoms[i] for i in m)) for m in raw['monomials']]
    result = {}
    for family, poly, v in zip(('Ricci','metric_scalar_curvature','metric','matter','metric_matter_trace'),polys,range(5),strict=True):
        rows = [defaultdict(Fraction) for _ in range(10)]
        for j, weight in enumerate(coeff.col(v)):
            if weight:
                w = Fraction(weight)
                for row, mon, a, b in raw['columns'][j]:
                    rows[row][monomials[mon]] += w * Fraction(a,b)
        audit = []
        for n,(i,j) in enumerate(itertools.combinations_with_replacement(range(4),2)):
            expanded = direct.component(poly,i,j)
            actual = {m:x for m,x in rows[n].items() if x}
            assert expanded == actual, (family,i,j)
            content = json.dumps([[m,str(x)] for m,x in sorted(actual.items())],separators=(',',':')).encode()
            audit.append({'indices':[i,j],'monomials':len(actual),'nonzero_coefficient_differences':0,
                          'common_polynomial_sha256':hashlib.sha256(content).hexdigest()})
        result[family] = audit
    return result


def coordinates(basis, cols):
    pivots = list(basis.T.rref()[1])
    assert len(pivots) == basis.cols
    transform = basis[pivots,:].inv() * cols[pivots,:]
    diff = basis * transform - cols
    return transform, sum(x != 0 for x in diff)


def main(args):
    start = time.perf_counter()
    cov = load(args.covariant)
    final = load(args.final)
    paths = {
        'phase1_code':args.archive/'metric/theory.py',
        'phase1_basis':args.archive/'metric/basis.json',
        'phase1_theory':args.archive/'metric/theory.json',
        'phase3_reference':args.archive/'matter/formal/evaluation.json',
        'matrix_market':args.archive/'spatial/formal/mapping_24.mtx',
        'embedding':args.archive/'spatial/formal/embedding.json',
        'component_terms':args.archive/'spatial/formal/poly_terms.json.gz',
        'frozen_covariant':args.covariant, 'frozen_final':args.final, 'source':Path(__file__)}
    hashes = {key:digest(path) for key,path in paths.items()}
    args.out.mkdir(exist_ok=False)
    sys.dont_write_bytecode = True
    sys.path.insert(0,str(paths['phase1_code'].parent))
    import theory as direct
    assert Path(direct.__file__).resolve() == paths['phase1_code'].resolve()
    M, ids = embedding(paths)
    reference = load(paths['phase1_theory'])
    assert reference['basis_sha256'] == hashes['phase1_basis']
    A, polys = canonical_pieces(direct, paths['phase1_basis'], ids, reference['targets'])
    component_audit = component_identity(paths['component_terms'], direct, polys, M*A)
    old = load(paths['phase3_reference'])['audit']['23']
    lam = sp.Rational(old['lambda_inferred'])
    chi = sp.Rational(old['chi_inferred'])
    standard = sp.Matrix([1, -sp.Rational(1,2),lam,-chi,0])
    traced = sp.Matrix([0,-1,4*lam,0,-chi])
    two = standard.row_join(traced)
    old_selected = sp.Matrix([sp.Rational(x) for x in old['selected']]+[0])
    assert old_selected == A*standard
    cov731 = sp.Matrix.hstack(*(sparse731(v) for v in cov['basis731']))
    final731 = sparse731(final['coeff731'])
    five, mismatch5 = coordinates(M*A,cov731)
    two_coords, mismatch2 = coordinates(M*A*two,cov731)
    Final = sp.Matrix([sp.Rational(x) for x in final['coeff24']])
    assert M*Final == final731
    normal, _ = coordinates(M*A,final731)
    coef_bianchi = sp.Matrix([five[0,j]/2+five[1,j] for j in range(five.cols)]).T
    comparison = {
        'input_sha256':hashes,
        'reference_coordinate_order':['Ricci','gR','g','T','gTrT'],
        'source_24_ids':ids,
        'reference_24x5':strings(A),
        'full_component_identities_verified':component_audit,
        'covariant_columns_in_five':strings(five),'731_coordinate_differences_for_five':mismatch5,
        'covariant_columns_in_E_and_gTraceE':strings(two_coords),'731_coordinate_differences_for_E_and_gTraceE':mismatch2,
        'coordinate_rank_frozen':int(cov731.rank()),'coordinate_rank_reference_E_gTraceE':int((M*A*two).rank()),
        'coordinate_combined_rank':int((M*A*two).row_join(cov731).rank()),
        'augmented_reconstruction_rank_5':int((M*A).rank()),
        'divergence_geometric_gradR_multiplier_by_covariant_column':strings(coef_bianchi)[0],
        'bianchi_constraint_rank':int(coef_bianchi.rank()),'bianchi_constraint_nullspace':[list(map(str,x)) for x in coef_bianchi.nullspace()],
        'final_in_five':list(map(str,normal)),
        'independent_phase3_comparison':[
            {'id':label,'discovered':str(c),'standard':str(e),'difference':str(c-e)}
            for label,c,e in zip(ids,Final,old_selected,strict=True)],
        'all731_differences':list(map(str,final731-M*old_selected)),
        'final_731_nonzero_differences':sum(x != 0 for x in final731-M*old_selected),
        'coefficient_support_sizes':[sum(bool(x) for x in col) for col in (Final,final731)],
        'time_s':time.perf_counter()-start,'maxrss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        'host':platform.node()}
    assert hashes == {key:digest(path) for key,path in paths.items()}
    with (args.out/'identification.json').open('x') as f:
        json.dump(comparison,f,indent=2)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive',type=Path,default=Path(__file__).resolve().parent / 'inputs')
    for name in ('covariant','final','out'):
        parser.add_argument('--'+name,type=Path,required=True)
    main(parser.parse_args())
