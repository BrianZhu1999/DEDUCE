"""Recover the initial and extended rational kernels from observations alone."""
import argparse
import gzip
import hashlib
import json
import math
import platform
import resource
import time
from fractions import Fraction
from pathlib import Path

import numpy as np
import sympy as sp

P = 1000003
COMP = {"time": [0], "mixed": [1, 2, 3], "trace": [4], "stf": [4, 5, 6, 7, 8]}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, obj):
    with path.open("x") as stream:
        json.dump(obj, stream, separators=(",", ":"))


def reconstruct(residue):
    bound = math.isqrt(P // 2)
    u, v, a, b = P, residue, 0, 1
    while abs(v) > bound:
        q = u // v
        u, v, a, b = v, u - q*v, b, a - q*b
    z = Fraction(v, b)
    assert abs(z.numerator) <= bound and z.denominator <= bound
    assert (residue * z.denominator - z.numerator) % P == 0
    return sp.Rational(z.numerator, z.denominator)


def old_kernel(block):
    rows = block["rows"]
    M = np.array([[x % P for x in row] for row in rows], dtype=np.int64)
    n = M.shape[1]
    order = list(range(len(M)))
    pivots = []
    for j in range(n):
        k = len(pivots)
        hits = np.flatnonzero(M[k:, j])
        if not len(hits):
            continue
        i = k + int(hits[0])
        M[[i, k]] = M[[k, i]]
        order[i], order[k] = order[k], order[i]
        M[k] = M[k] * pow(int(M[k,j]), -1, P) % P
        f = M[:,j].copy()
        f[k] = 0
        M[:] = (M - f[:,None] * M[k]) % P
        pivots.append(j)
    rank = len(pivots)
    free = [i for i in range(n) if i not in pivots]
    K = sp.zeros(n, len(free))
    for d, j in enumerate(free):
        K[j,d] = 1
        for i, col in enumerate(pivots):
            K[col,d] = reconstruct(-int(M[i,j]) % P)
    assert K[free,:] == sp.eye(len(free))
    return K, {"prime": P, "pivot_rows": order[:rank], "pivot_columns": pivots, "free_columns":free,
               "rank":rank, "shape":[len(rows),n]}


def global_sparse(K, columns):
    return [[[columns[j],str(v)] for j,v in enumerate(K.col(i)) if v] for i in range(K.cols)]


def integer_product(rows,K):
    scales = [int(sp.ilcm(*[v.q for v in K.col(j)])) for j in range(K.cols)]
    integer = np.array([[int(K[i,j]*scales[j]) for j in range(K.cols)] for i in range(K.rows)],dtype=object)
    return np.array(rows,dtype=object) @ integer, scales


def basis_id(K, columns):
    return global_sparse(K,columns)


def main(old, batch, out):
    out.mkdir()
    started = time.perf_counter()
    blocks = {d["block"]:d for d in map(json.loads,gzip.open(old,'rt'))}
    original, cert, residuals = {}, {}, {}
    for b,d in blocks.items():
        K, cert[b] = old_kernel(d)
        product,_ = integer_product(d["rows"], K)
        assert not np.any(product) and K.rank()==K.cols
        original[b] = K
        residuals[b] = {"scalar_checks":product.size,"nonzero":int(np.count_nonzero(product))}
    write(out/'kernel17.json', {b:global_sparse(K,blocks[b]['columns']) for b,K in original.items()})
    write(out/'baseline_certificate.json', {"input_sha256":sha(old),"blocks":cert,"residuals":residuals})
    base_sec = time.perf_counter()-started
    constraints = {b:sp.zeros(0,k.cols) for b,k in original.items()}
    added = {b:[] for b in blocks}
    curve = []
    base_rank = sum(d["rank"] for d in cert.values())
    for d in map(json.loads,gzip.open(batch,'rt')):
        ranks, projected = {}, {}
        for b, idx in COMP.items():
            cols = blocks[b]['columns']
            rows = [[d["integer_rows"][i][j] for j in cols] for i in idx]
            added[b].extend(rows)
            product = sp.Matrix(rows)*original[b]
            constraints[b] = constraints[b].col_join(product)
            ranks[b] = cert[b]['rank'] + constraints[b].rank()
            projected[b] = [[str(v/d["denominator"]) if isinstance(d["denominator"],int) else str(v/int(d["denominator"])) for v in row] for row in product.tolist()]
        curve.append({"id":d["id"],"ranks":ranks,"joint":sum(ranks.values()),"residuals_on_kernel17":projected})
    write(out/'rank_prefix.json',curve)
    kernel={}
    merged={}
    for b,K in original.items():
        surviving = sp.Matrix.hstack(*constraints[b].nullspace())
        result = K*surviving
        assert result.rank()==result.cols
        rows = blocks[b]["rows"]+added[b]
        product,_ = integer_product(rows,result)
        assert not np.any(product)
        merged[b] = {"shape":[len(rows),result.rows],"rational_rank":result.rows-result.cols,
                     "nullity":result.cols,"scalar_checks":int(product.size),"nonzero":0,
                     "old_null_coordinate_map":[[str(x) for x in row] for row in surviving.tolist()]}
        kernel[b]=basis_id(result,blocks[b]['columns'])
    write(out/'kernel12.json',kernel)
    write(out/'receipt.json', {"host":platform.node(),"source_sha256":sha(Path(__file__)),
        "matrix_old":str(old),"matrix_old_sha256":sha(old),"matrix_batch":str(batch),"matrix_batch_sha256":sha(batch),
        "kernel17_sha256":sha(out/'kernel17.json'),"kernel12_sha256":sha(out/'kernel12.json'),
        "base_rank":base_rank,"joint_rank":curve[-1]['joint'],"included_count":len(curve),"blocks":merged,
        "baseline_s":base_sec,"elapsed_s":time.perf_counter()-started,"peak_RSS_KiB":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    for arg in ("old","batch","out"):
        ap.add_argument(arg,type=Path)
    par=ap.parse_args()
    main(par.old,par.batch,par.out)
