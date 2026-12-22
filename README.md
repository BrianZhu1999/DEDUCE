# DEDUCE

DEDUCE, **Deductive Equation Discovery Under Conservation and Equivariance**,
discovers governing equations from field observations while compiling exact
conservation and symmetry constraints into the candidate space.

## Install

```bash
conda env create -f environment.yml
conda activate deduce
python -m pip install -e .
```

## Case workflows

Scalar transport and variable-coefficient flux are generated directly with
the repository environment:

```bash
python scripts/run_cases.py --case transport --config configs/transport.json --output runs/transport
python scripts/run_cases.py --case flux --config configs/flux.json --output runs/flux
```

The flux configuration contains the six prescribed-profile conditions at 0%
and 1% noise. Each condition writes its own observation archive and metadata.

The three-dimensional compressible-flow protocol uses JAX-Fluids and is
restricted to `super-server`:

```bash
python cases/compressible_flow/generate_data.py \
  --case cases/compressible_flow/configs/case48_a.json \
  --numerical cases/compressible_flow/configs/numerical.json \
  --output runs/compressible_flow/a48 --grid 48 --trajectory a
```

The numerical-relativity protocol uses the Einstein Toolkit and is also run
on `super-server`:

```bash
python cases/gravity/generate_data.py \
  --executable /path/to/cactus_dustsupp \
  --parameter-file cases/gravity/configs/initial.par \
  --output runs/gravity/initial --mpi 4 --launcher mpirun --cactus-level 3
```

No generated field archives are stored in this repository. Every run writes a
machine-readable record containing its configuration, output paths and solver
metadata.

## Repository map

- `src/deduce/`: constraint algebra, canonical expression handling, sparse fitting and result records.
- `cases/transport/`: scalar advection-diffusion generator.
- `cases/flux/`: conservative variable-coefficient flux generator for the six paper conditions.
- `cases/compressible_flow/`: JAX-Fluids configurations, field exporters and runner.
- `cases/gravity/`: Einstein Toolkit parameter files and runner.
- `baselines/`: open sparse-regression adapter and frozen comparison protocols.
- `configs/`: transport and flux case configurations.
- `manifests/`: field schemas and the paper's machine-readable result records.
- `scripts/`: case and discovery entry points.
- `tests/`: deterministic transport, flux and schema checks.

## DEDUCE core

`src/deduce/discovery.py` contains the constraint compiler, canonical
expression cache and constrained sparse fitting used by the case workflows.
The compiler solves \(A c=b\) by returning a particular solution and a basis
for the null space. Sparse fitting then estimates the free coordinates from
the field matrix.

## Results in the manuscript

The CSV files in `manifests/results/` record the values used in the paper:

- `transport_summary.csv` and `flux_profiles.csv` cover scalar transport and variable-coefficient flux.
- `compressible_flow_candidates.csv`, `compressible_flow_equations.csv`, `compressible_flow_scores.csv`, `compressible_flow_heldout.csv` and `compressible_flow_system.csv` cover the fluid candidate space and evaluations.
- `gravity_selection.csv`, `gravity_convergence.csv` and `gravity_term_amplitudes.csv` cover gravity selection and convergence.
- `method_summary.csv` collects the method-level summaries.

## Tests

```bash
pytest -q
```

## Supplementary films

The three supplementary films are presented at [DEDUCE supplementary films](https://brianzhu1999.github.io/DEDUCE/).
