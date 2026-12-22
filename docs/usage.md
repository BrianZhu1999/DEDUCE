# DEDUCE commands

All commands use repository-relative paths and write a new run directory.

## Smoke run

```bash
python scripts/run_cases.py --case all --config configs/smoke.json --output runs/smoke
```

This creates compact transport, flux, compressible-flow and gravity fields and checks the common result schema.

## Paper cases

```bash
python scripts/run_cases.py --case transport --config configs/transport.json --output runs/transport
python scripts/run_cases.py --case flux --config configs/flux.json --output runs/flux
python scripts/run_cases.py --case compressible_flow --config configs/compressible_flow.json --output runs/compressible_flow
python scripts/run_cases.py --case gravity --config configs/gravity.json --output runs/gravity
```

The output directory contains `fields.npz` or `observations.npz`, `metadata.json`, `equations.json` and `run.json`.

The [flux case](../cases/flux/) stores the six observation archives under `runs/flux/flux/<condition>/observations.npz`. The condition identifiers match the [coefficient estimates](../manifests/results/flux_profiles.csv) for Extended Data Fig. 1b.

## Tests

```bash
pytest -q
```
