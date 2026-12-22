# Analytical spacetimes

## Construct the operator bases

```bash
python cases/analytical_gravity/generate_split.py --output runs/spatial
python cases/analytical_gravity/build_basis.py --output runs/tensors
```

The first command separates time and spatial contractions and produces the 731 operators used in the chart calculation. The second enumerates index pairings in four and five dimensions, removes equivalent contractions and imposes the divergence identities. It writes the quadratic-curvature bases in `quadratic/` and the four-dimensional basis through fourth derivatives in `expressions/candidates4D.csv`. The analyses below load the corresponding catalogues in `inputs/`.

## Recover a second-order equation

```bash
python cases/analytical_gravity/discover.py --output runs/charts
```

Use a new directory on Linux. The input contains the metric, its partial derivatives and the stress-energy tensor in 349 coordinate charts, together with the polynomial representation of the 731 rotation-compatible operators. The calculation evaluates these polynomials in exact arithmetic. It finds the null space of the first 336 charts and intersects it with the relations from the remaining 13 charts.

The linear change-of-coordinates test acts on that null space. A symbolic calculation checks nonlinear coordinate changes and the divergence constraint selects the conserved geometric combination. The resulting coefficients are in `divergence/final.json`. The subsequent identification step expresses the equation in the metric basis. Validation evaluates fixed coefficients in additional charts, including a radiation universe. The zero-cosmological-constant vacuum fields provide a separate comparison.

## Distinguish fourth-order theories

```bash
python cases/analytical_gravity/fourth_order.py --output runs/analytical.json
```

The program differentiates each metric at the coordinates in [points.json](inputs/fourth/points.json) and evaluates the [contractions](inputs/fourth/candidates4D.csv) using the index pairings in the same directory. The six columns are the metric, the Einstein tensor multiplied by 4/3, two fourth-order tensors, the stress-energy tensor and its trace times the metric.

The output gives the independent relations before and after adding charged black hole observations. The vacuum calculation uses the four geometric columns. In each case, the held-out points test the inferred relations without adjusting their coefficients.
