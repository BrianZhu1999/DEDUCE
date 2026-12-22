"""Extend the frozen contraction and normal-slice compilers by one new jet order."""
from argparse import ArgumentParser
from collections import Counter
import gzip
import hashlib
import itertools
import json
import math
from pathlib import Path
import platform
import resource
import sys
from time import perf_counter

import sympy as sp

PARENT = Path(__file__).resolve().parents[1]
R1 = PARENT/"compiler"
P1 = PARENT/"inputs/metric"
sys.path.insert(0, str(R1))
import syntax9 as syntax
import syntax9_cert as base_cert
import syntax9_upper as base_upper
import normal9 as old_normal

FAMILIES = {"D4":(4,), "D31":(3,1)}
D = range(4)


def write(path, content):
    data = json.dumps(content, ensure_ascii=False, separators=(",",":")).encode()
    with path.open("xb") as f:
        f.write(gzip.compress(data, mtime=0) if path.suffix==".gz" else data)


def canonical_slot(parts):
    return tuple(sorted(parts[:2])+sorted(parts[2:]))


def normal_coordinates(m):
    slots=[p+q for p in itertools.combinations_with_replacement(D,2)
           for q in itertools.combinations_with_replacement(D,m)]
    index={s:i for i,s in enumerate(slots)}
    coeff={}
    row_ids=[]
    for i in D:
        for tail in itertools.combinations_with_replacement(D,m+1):
            row_ids.append((i,)+tail)
            for j,q in enumerate(tail):
                col=index[canonical_slot((i,q)+tail[:j]+tail[j+1:])]
                cell=len(row_ids)-1,col
                coeff[cell]=coeff.get(cell,0)+1
    A=sp.SparseMatrix(len(row_ids),len(slots),coeff)
    ech,pivots=A.rref()
    assert len(pivots)==len(row_ids)
    free=[i for i in range(len(slots)) if i not in pivots]
    # The map to the independent slots is a right inverse to restriction.
    ker=sp.MutableSparseMatrix(len(slots),len(free),{})
    for j,col in enumerate(free):
        ker[col,j]=1
    for row,col in enumerate(pivots):
        for j,idx in enumerate(free):
            if ech[row,idx]: ker[col,j]=-ech[row,idx]
    assert A*ker==sp.zeros(A.rows,len(free))
    assert ker.extract(free,range(len(free)))==sp.eye(len(free))
    den=math.lcm(*(int(v.q) for v in ker.values()))
    enc=[[] for _ in slots]
    for i,j,v in ker.row_list():
        enc[i].append([j,int(v*den)])
    variable_data=dict(ordered_slots=slots,free_slots=[slots[j] for j in free],
                       rows_per_slot=enc,denominator=den,gauge_rank=len(pivots))
    # Minor block structure is indexed by the total multiset of metric/derivative labels.
    minor=A[:,pivots]
    determinant=int(minor.to_DM().det())
    assert determinant
    cert=dict(order=m,row_ids=row_ids,pivot_columns=pivots,rank=len(pivots),
              determinant=determinant,rows=len(row_ids),cols=len(slots),
              free_count=len(free),entries=[[r,c,v] for (r,c),v in sorted(coeff.items())])
    return variable_data, cert, {s:enc[i] for i,s in enumerate(slots)}


def pattern(rep):
    edges=rep["slot_pairs"]
    n=6
    trace=tuple((n,n+1)) in [tuple(e) for e in edges]
    symbols=[""]*n
    internal=iter("cdefgh")
    for i,j in edges:
        if j<n:
            symbols[i]=symbols[j]=next(internal)
        elif i<n:
            symbols[i]="ab"[j-n]
    assert all(symbols)
    return ("@" if trace else "")+"".join(symbols)


def normal_column(name, basis):
    """Numerator of the symmetric contraction, denominator twice the slot denominator."""
    labels=name.lstrip("@")
    dummy=sorted(set(labels)-set("ab"))
    out=Counter()
    sign=(-1,1,1,1)
    for i,j in itertools.combinations_with_replacement(D,2):
        if name.startswith("@") and i!=j: continue
        for vals in itertools.product(D,repeat=len(dummy)):
            lookup=dict(zip(dummy,vals))
            scale=math.prod(sign[a] for a in vals)*(sign[i] if name.startswith("@") else 1)
            for a,b in [(i,j),(j,i)]:
                lookup.update(a=a,b=b)
                coords=tuple(lookup[ch] for ch in labels)
                for v,w in basis[canonical_slot(coords)]:
                    out[i,j,v]+=scale*w
    return {k:v for k,v in out.items() if v}


def run(root,pilot):
    overall=perf_counter()
    files=[P1/"generate.py",P1/"basis.json",R1/"syntax9.py",R1/"syntax9_cert.py",R1/"syntax9_upper.py",R1/"normal9.py"]
    hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    hist=syntax.historical_module(P1)
    owner=root/("syntax_normal_pilot" if pilot else "normal_extra")
    owner.mkdir(exist_ok=False)
    syntax_dir=owner if pilot else root/"syntax_extra"
    cert_dir=owner if pilot else root/"syntax_extra_cert"
    if not pilot:
        syntax_dir.mkdir()
        cert_dir.mkdir()
    timing={}
    inventory={}
    identities={}
    v_orbits=None
    for key,family in FAMILIES.items():
        t=perf_counter()
        group,count=syntax.count_family(family,4)
        reps,lookup=syntax.all_orbits(hist,family,group,count["symmetry_orbits"],[])
        assert len(lookup)==count["raw_pairings"]
        write(syntax_dir/(key+"_orbits.json"),reps)
        timing[key+"_enumeration_s"]=perf_counter()-t
        inventory[key]=count
        if key=="D4": v_orbits=reps
        if pilot and key!="D4": continue
        t=perf_counter()
        proof=base_cert.certify(hist,family,4,syntax_dir)
        proof.pop("wall_s")
        write(cert_dir/(key+"_basis.json"),proof)
        timing[key+"_lower_s"]=perf_counter()-t
        t=perf_counter()
        identities[key]=base_upper.antisym(family,4,hist,cert_dir)
        timing[key+"_upper_s"]=perf_counter()-t
    write(syntax_dir/"counts.json", inventory)
    write(cert_dir/"determinant_identities.json",identities)
    for m in ([4] if pilot else [3,4]):
        t=perf_counter()
        var,cert,lookup=normal_coordinates(m)
        timing["normal_coordinates_"+str(m)+"_s"]=perf_counter()-t
        write(owner/f"variables{m}.json",var)
        write(owner/f"radial{m}.json",cert)
    t=perf_counter()
    indexed=sorted((pattern(rec),rec["id"]) for rec in v_orbits)
    if pilot: indexed=indexed[:3]
    names=[x for x,j in indexed]
    cols=[normal_column(name,lookup) for name in names]
    denom=2*var["denominator"]
    timing["normal_column_s"]=perf_counter()-t
    t=perf_counter()
    cert,rows,encoded=old_normal.certify(cols,denom)
    basis=[names[j] for j in cert["basis_indices"]]
    timing["normal_exact_elimination_s"]=perf_counter()-t
    write(owner/"basis.json",dict(patterns=names,basis=basis,raw_orbit_ids=[j for x,j in indexed],**cert))
    write(owner/"polynomials.json.gz",dict(rows=rows,denominator=denom,coeffs_by_pattern=dict(zip(names,encoded))))
    rec=dict(pilot=pilot,counts={k:[v["raw_pairings"],v["symmetry_orbits"],v["independent"]] for k,v in inventory.items()},
             basis=basis,timings=timing,total_s=perf_counter()-overall,peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
             host=platform.node(),frozen_inputs=hashes,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    write(owner/"receipt.json",rec)
    print(json.dumps(rec))


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("mode",choices=["pilot","formal"])
    parser.add_argument("root",type=Path)
    args=parser.parse_args()
    run(args.root,args.mode=="pilot")
