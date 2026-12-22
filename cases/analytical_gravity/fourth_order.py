"""Identify exact second- and fourth-order relations across distinct spacetimes."""
import argparse
import json
from itertools import combinations_with_replacement
from pathlib import Path

import sympy as sp

from contractions import evaluate, LIBRARY
from metrics import make_record, vacuum_record, unpack


def matrix(rows):
    return sp.Matrix([[sp.Rational(x) for x in row['v']] for row in rows])


def encode(m):
    return [[str(x) for x in row] for row in m.tolist()]


def certify(x):
    row_indices = list(x.T.rref()[1])
    sub = x[row_indices, :]
    rank = len(row_indices)
    pivots = list(sub.rref()[1])
    minor = sub[:, pivots]
    det = minor.det()
    null = sub.nullspace()
    assert det and len(pivots) == rank and len(null) == x.cols-rank
    assert all(x*v == sp.zeros(x.rows,1) for v in null)
    assert not null or sp.Matrix.hstack(*null).rank() == len(null)
    return {'nrows':x.rows, 'ncols':x.cols, 'rank':rank, 'kernel':[[str(a) for a in v] for v in null],
            'minor_rows':row_indices,'minor_cols':pivots,'minor':encode(minor),'determinant':str(det),
            'verified_zero_entries':x.rows*len(null)}


def observe(points):
    rows = []
    for i, point in enumerate(points):
        if point["system"] == "mk":
            data = vacuum_record(point["group"], point["params"], point["point"], i)
        else:
            data = make_record(point["system"], point["point"], point["id"])
        tensors = evaluate(*unpack(data))
        for a, b in combinations_with_replacement(range(4), 2):
            rows.append(dict(id=point["id"], ij=[a, b], v=list(map(str, tensors[:, a, b]))))
    return matrix(rows)


def discover(points):
    history = observe(points["history_dev"])
    charged = observe(points["charged_dev"])
    joint = history.col_join(charged)
    vacuum = observe(points["mk_dev"])[:, :4]
    report = {"basis": ["g", "4G/3", "H1", "H2", "T", "g trace(T)"],
              "black_hole_and_dust": certify(history), "charged": certify(charged),
              "with_charged": certify(joint), "vacuum_geometry": certify(vacuum)}
    report["rank_with_each_charged_point"] = [
        history.col_join(charged[i:i+10, :]).rank() for i in range(0, charged.rows, 10)]
    for key, group, ncols in (("with_charged", "holdout", 6), ("vacuum_geometry", "mk_holdout", 4)):
        test = observe(points[group])[:, :ncols]
        result = report[key]
        result["held_out_points"] = test.rows // 10
        result["held_out_nonzero_components"] = [
            sum(int(v != 0) for v in test * sp.Matrix(list(map(sp.Rational, relation))))
            for relation in result["kernel"]]
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    path = parser.parse_args().output
    report = discover(json.loads((LIBRARY / "points.json").read_bytes()))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
