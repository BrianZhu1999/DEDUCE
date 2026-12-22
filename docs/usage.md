# Usage

## Transport and flux

```bash
python scripts/run_cases.py --case transport --config configs/transport.json --output runs/transport
python scripts/run_cases.py --case flux --config configs/flux.json --output runs/flux
```

The flux run creates six condition directories. Each directory contains
`observations.npz`, `metadata.json` and the run record.

## Compressible flow

The JAX-Fluids runner must execute on `super-server`:

```bash
python cases/compressible_flow/generate_data.py \
  --case cases/compressible_flow/configs/case48_a.json \
  --numerical cases/compressible_flow/configs/numerical.json \
  --output runs/compressible_flow/a48 --grid 48 --trajectory a
```

## Gravitation

The Einstein Toolkit runner must execute on `super-server`:

```bash
python cases/gravity/generate_data.py \
  --executable /path/to/cactus_dustsupp \
  --parameter-file cases/gravity/configs/initial.par \
  --output runs/gravity/initial --mpi 4 --launcher mpirun --cactus-level 3
```

## Constrained fitting

`deduce.discovery.ConstraintCompiler` accepts a constraint matrix `A` and
right-hand side `b`, and returns a particular solution and a null-space basis.
`fit_sparse` then estimates coefficients in that constrained space from a
feature matrix and measured derivative vector.
