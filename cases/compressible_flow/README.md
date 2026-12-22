# Three-dimensional compressible flow

DEDUCE fits the mass, momentum and energy balances on flow A, chooses a
structure on flow B and evaluates it on flow C. Each flow starts from a
different initial condition in a periodic cube.

Run these commands from the repository root. See the
[flow environment](../../docs/usage.md#compressible-flow) for dependencies.

## Flow fields

Use [JAX-Fluids](https://github.com/tumaer/JAXFLUIDS/tree/819edcd2f496e1719d1f7db751d06b9fd9a1f3cc)
with double precision. Install the solver in a separate environment and
simulate the three flows with 24, 48 and 96 cells per axis:

```bash
conda create -n deduce-solver python=3.12 pip
conda activate deduce-solver
python -m pip install -r cases/compressible_flow/solver/requirements.txt
python cases/compressible_flow/generate_data.py --all --output runs/flow/fields
```

Each folder from `a24` to `c96` contains the solver settings and an HDF5
archive with 61 snapshots. To generate a single flow, for example:

```bash
python cases/compressible_flow/generate_data.py \
  --case cases/compressible_flow/configs/case48_a.json \
  --numerical cases/compressible_flow/configs/numerical.json \
  --grid 48 --trajectory a --output runs/single/a48
```

## Equations

Activate the [analysis environment](../../docs/usage.md#compressible-flow)
for the remaining steps. Set `OPENBLAS_NUM_THREADS=2`, `MKL_NUM_THREADS=2`
and `OMP_NUM_THREADS=2` before running the regression comparisons.

The supplied operator basis combines conservation, rotations, reflections
and Galilean boosts. To construct it from the expression grammar, run:

```bash
python cases/compressible_flow/compile_operators.py --output runs/flow/operators.json.gz
```

This reduces 273070 candidate coefficients to 279 independent directions.
Pass `--operators runs/flow/operators.json.gz` to use the newly compiled basis.
By default the following command uses the basis in this directory:

```bash
python cases/compressible_flow/discover.py --fields runs/flow/fields \
  --output runs/flow/analysis --device cuda:0
```

The projection integrates each field against space-time test functions.
DEDUCE fits the coefficients on the 48-cell grid of flow A. On flow B,
the change in residual between the 48- and 96-cell grids sets the tolerance
for choosing the simplest structure. The selected equations have 117 terms:
6 in the mass balance, 15 in each momentum balance and 66 in the energy balance.

`selected.json` gives the equations and the relative residual on each grid
of flow C. `candidates.csv` lists the size, residual and grid dependence of
each candidate. To repeat selection with the projected data:

```bash
python cases/compressible_flow/discover.py --grids runs/flow/analysis/grids \
  --output runs/flow/refit
```

## Sparse regression

The five regressors fit the same operator basis on the three grids of
flow A. Each method selects the sparsest admissible expansion on flow B,
breaking ties by validation residual and then by hyperparameter value.

```bash
python baselines/compressible_flow.py --analysis runs/flow/analysis \
  --output runs/flow/regression
```

[Regression settings](../../baselines/compressible_flow_protocol.json)
specify the parameter values for each method. `comparison.json` records the
validation results and the relative residuals on flow C.

## Grid extrapolation

```bash
python cases/compressible_flow/extrapolate.py --analysis runs/flow/analysis \
  --output runs/flow/extrapolation
```

The changes in four projected quantities across the three grids of flow A
give a median convergence order of 2.05542. Richardson extrapolation of the
weak observations on A and B allows a second fit and selection over the
same structures stored in `analysis/structures.json.gz`.

## Noisy observations

```bash
python cases/compressible_flow/noise.py --analysis runs/flow/analysis \
  --fields runs/flow/fields --output runs/flow/noise --device cuda:0
python baselines/compressible_flow_noise.py --analysis runs/flow/analysis \
  --grids runs/flow/noise/grids --output runs/flow/noisy_regression
```

On the 48-cell grid of flow C, each seed from 47001 to 47005 adds independent
Gaussian errors with a standard deviation of 1% of the space-time standard
deviation of each measured field. The measurements are density, three
velocity components and temperature. Pressure and energy follow from the
equation of state.

All six methods fit frames 0 to 20, select on frames 40 to 60 and evaluate
the fitted coefficients on clean flow B. DEDUCE chooses the simplest system
within 10% of the minimum validation residual. Each regressor selects its
parameter by validation residual. To reuse the noisy observations, replace
`--fields runs/flow/fields` in the first command with
`--grids runs/flow/noise/grids`.
