# Case studies

Run commands from the repository root. The [default environment](../environment.yml) includes the scalar and gravitational analyses.

## Scalar transport

```bash
python scripts/run_cases.py --case all --output runs
python cases/transport/discover.py --data runs/transport --condition s60_000 --output runs/transport_fit
python cases/flux/discover.py --data runs/flux --condition flux1399 --output runs/flux_fit
python cases/transport/trial.py --protocol fixed --trial 0 --output runs/fixed
python cases/transport/trial.py --protocol recursive --trial 0 --output runs/recursive
```

The generator creates one observation archive per condition and a metadata file in each case directory. The independent trial series use indices 0 through 719. See [transport](../cases/transport/), [flux](../cases/flux/) and [comparison methods](../baselines/).

## Compressible flow

The [flow guide](../cases/compressible_flow/) describes the JAX-Fluids installation and data export. After exporting the fields, activate the flow analysis environment:

```bash
conda create -n deduce-flow python=3.12 pip
conda activate deduce-flow
python -m pip install -e ".[flow,test]"
python cases/compressible_flow/discover.py --fields runs/flow/fields --output runs/flow/analysis
python baselines/compressible_flow.py --analysis runs/flow/analysis --output runs/flow/regression
```

## Gravitation

Use a fresh output directory for the exact chart calculation.

```bash
python cases/analytical_gravity/discover.py --output runs/charts
python cases/analytical_gravity/fourth_order.py --output runs/analytical.json
python cases/gravity/discover.py --output runs/gravity
```

The first two commands use [analytical spacetimes](../cases/analytical_gravity/). The last uses the numerical design matrices. The [numerical relativity guide](../cases/gravity/) describes the initial data, evolution, field assembly and matrix construction.

## Fitting a feature matrix

Store the sample-by-feature matrix `X` and a single target vector `y` in a NumPy archive. The optional pair `A`, `b` imposes the coefficient constraints $Ac=b$. The explicit solver refits the retained columns after thresholding. For a homogeneous equation, use `--implicit` with `X` and optional homogeneous constraints. Each row of the returned basis is a unit vector.

```bash
python scripts/run_discovery.py --features explicit.npz --output runs/fit.json
python scripts/run_discovery.py --features implicit.npz --implicit --output runs/relations.json
```
