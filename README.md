# DEDUCE

**Deductive Equation Discovery Under Conservation and Equivariance**

DEDUCE uses conservation laws and symmetries to constrain whole equations before fitting their coefficients to field observations.

[Supplementary movies](https://brianzhu1999.github.io/DEDUCE/) · [Case studies](docs/usage.md) · [Numerical results](manifests/results/)

## Getting started

Run the commands below from the repository root on Linux with Python 3.12.
For scalar transport and gravity:

```bash
conda env create -f environment.yml
conda activate deduce
python scripts/run_cases.py --case all --output runs
python cases/transport/discover.py --data runs/transport --condition s60_000 --output runs/recovered
python cases/flux/discover.py --data runs/flux --condition flux1399 --output runs/recovered
```

At a single speed, a constant drift and a velocity-dependent flux give the same observations. Compare the first fit with an unconstrained search by adding `--unconstrained` and choosing a separate output directory.

## Case studies

- [Uniform transport](cases/transport/): change the reference frame to determine how the flux depends on velocity.
- [Prescribed velocity profiles](cases/flux/): constrain advection and compression to form a single conservative flux.
- [Compressible flow](cases/compressible_flow/): fit five coupled balances on one flow, select equations on a second flow across resolutions and evaluate them on a third. This case uses a separate [flow environment](docs/usage.md#compressible-flow).
- [Analytical spacetimes](cases/analytical_gravity/): identify covariant, conserved equations and use a charged black hole to distinguish theories of gravity.
- [Numerical relativity](cases/gravity/): compare tensor equations across grids and test whether removing a term changes the residual beyond the discretization error.

## Working with observations

[Comparison methods](baselines/) and [matrix-based fits](docs/usage.md#fitting-a-feature-matrix) take observations or numerical design matrices as inputs.
The [result files](manifests/results/) give the recovered terms, coefficients and errors for the case studies.

Run the tests in the active environment with `python -m pytest -q`.
