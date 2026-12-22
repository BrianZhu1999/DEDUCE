"""Refit fixed structures after Richardson extrapolation of the weak observations."""
import argparse
import gzip
import json
from fractions import Fraction
from pathlib import Path

import numpy as np

from discover import GRIDS, grid, equations, load_operators, rank_models, relative_residual
from search import TrainingSearch


def structures(analysis):
    with gzip.open(analysis/"structures.json.gz", "rt") as stream:
        return [{pivot: dict(row) for pivot, row in system} for system in json.load(stream)]


def refit(systems, training, operators):
    search = TrainingSearch(operators, training["X"], training["y"])
    for i, system in enumerate(systems):
        model, _ = search.fit(system, None)
        if model != i:
            raise ValueError("Duplicate structure")
    return search.records


def convergence(grids):
    entries={}
    for track in 'ab':
        for key in ('target','particular','X','scalar'):
            coarse,middle,fine=(grids[n,track][key] for n in GRIDS)
            previous=(coarse-middle).ravel()
            current=(middle-fine).ravel()
            old,new=map(float,(np.linalg.norm(previous),np.linalg.norm(current)))
            invariant=max(old,new)<=64*np.finfo(float).eps*max(np.linalg.norm(fine),1.)
            entry={'coarse_change':old,'fine_change':new,'invariant_at_roundoff':bool(invariant)}
            if not invariant and min(old,new)>0:
                entry['order']=float(np.log2(old/new))
                entry['cosine']=float(np.dot(previous,current)/(old*new))
            entries[f'{track}_{key}']=entry
    active=[v for v in entries.values() if not v['invariant_at_roundoff']]
    measurable=bool(active) and all('order' in v for v in active)
    span=max(v['order'] for v in active)-min(v['order'] for v in active) if measurable else None
    valid=measurable and span<=0.75 and all(0.5<=v['order']<=6 and v['cosine']>=.9 for v in active)
    train_orders=[v['order'] for name,v in entries.items() if name.startswith('a_') and 'order' in v]
    return {'blocks':entries,'max_order_spread':span,'passed':bool(valid and train_orders),
            'order_from_training':float(np.median(train_orders)) if valid and train_orders else None}


def limit(middle, fine, p):
    return {k: fine[k]+(fine[k]-middle[k])/(2**p-1) for k in ('X','y','target','particular')}


def extrapolate(folder, systems, operators):
    blocks = {(n, flow): grid(folder, n, flow) for n in GRIDS for flow in "ab"}
    for (n, flow), block in blocks.items():
        for key in ("particular", "scalar"):
            block[key] = np.load(folder/f"{n}{flow}"/f"{key}.npy", mmap_mode="r")
    check = convergence(blocks)
    if not check["passed"]:
        raise ArithmeticError(f"Grid convergence check failed: {check}")
    p = check["order_from_training"]
    training = limit(blocks[48, "a"], blocks[96, "a"], p)
    validation = limit(blocks[48, "b"], blocks[96, "b"], p)
    models = refit(systems, training, operators)
    rows, choice, best = rank_models(models, blocks[96, "b"], validation)
    theta = models[choice["id"]]["theta_exact"]
    c = np.array([float(Fraction(v)) for v in theta])
    transfer = {str(n): relative_residual(grid(folder, n, "c"), c) for n in GRIDS}
    return dict(convergence=check, candidates=len(rows), eligible=sum(r["eligible"] for r in rows),
                selected=choice, minimum=best, transfer=transfer,
                equations=equations(operators, theta)), c


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--operators", type=Path)
    args = parser.parse_args()
    result, coefficients = extrapolate(args.analysis/"grids", structures(args.analysis),
                                       load_operators(args.operators))
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output/"selected.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    np.save(args.output/"coefficients.npy", coefficients)
    print(result["convergence"]["order_from_training"], result["selected"])
