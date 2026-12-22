# Compressible-flow case

This case uses the published JAX-Fluids protocol for three-dimensional
compressible flow. The repository stores the case and numerical JSON files,
the three frozen initial-condition configurations and the field exporters.
JAX-Fluids is the solver dependency.

Run on `super-server` from the repository root:

```bash
python cases/compressible_flow/generate_data.py \
  --case cases/compressible_flow/configs/case48_a.json \
  --numerical cases/compressible_flow/configs/numerical.json \
  --output runs/compressible_flow/a48 --grid 48 --trajectory a
```

Use `case48_c.json` with `numerical_c.json` and `--trajectory c` for the
independent third flow. The exporter writes the solver field archive and a
machine-readable receipt. The candidate-space, equation, score and held-out
records used in the manuscript are in `manifests/results/`.
