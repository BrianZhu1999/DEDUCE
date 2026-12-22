# DEDUCE

DEDUCE (Deductive Equation Discovery Under Conservation and Equivariance) identifies governing equations from field observations together with exact conservation and symmetry constraints.

This repository contains the DEDUCE engine, the four paper cases and the commands that generate their input fields, equation records and numerical summaries.

## Install

```bash
conda env create -f environment.yml
conda activate deduce
python -m pip install -e .
```

The full case commands run on the project Linux compute node. A compact smoke run uses the same field names and result schema:

```bash
python scripts/run_cases.py --case all --config configs/smoke.json --output runs/smoke
pytest -q
```

Run a paper case with its frozen protocol:

```bash
python scripts/run_cases.py --case transport --config configs/transport.json --output runs/transport
python scripts/run_cases.py --case flux --config configs/flux.json --output runs/flux
python scripts/run_cases.py --case compressible_flow --config configs/compressible_flow.json --output runs/compressible_flow
python scripts/run_cases.py --case gravity --config configs/gravity.json --output runs/gravity
```

Each run writes the generated fields, the selected equation terms, the protocol settings and machine-readable result summaries.

## Repository map

- `src/deduce/`: exact constraint algebra, field generators and result utilities.
- `cases/transport/`: scalar advection-diffusion case.
- [`cases/flux/`](cases/flux/): three prescribed velocity profiles at 0% and 1% noise, with [results for each condition](manifests/results/flux_profiles.csv).
- `cases/compressible_flow/`: three-dimensional compressible-flow case.
- `cases/gravity/`: metric, matter and candidate-tensor case.
- `baselines/`: method adapters and protocol metadata for the paper comparisons.
- `configs/`: case and smoke settings.
- `manifests/`: field schemas and compact source tables.
- `scripts/`: case execution and package checks.
- `tests/`: deterministic schema tests.
- `docs/`: case descriptions and command reference.

## Citation

Citation metadata is provided in `CITATION.cff`.

## Supplementary films

The three supplementary films are presented at [DEDUCE supplementary films](https://brianzhu1999.github.io/DEDUCE/). The page is deployed from `site/` by GitHub Pages.
