# Baseline adapters

The repository exposes a small, runnable adapter for the scalar transport
schema. It consumes the observation archive written by the transport case
generator (`x`, `t` and `u`) and returns one JSON equation record. The feature
library is `u_x` and `u_xx`; the protocol grid is in
[`transport_protocol.json`](transport_protocol.json).

```bash
python baselines/sparse_adapter.py \
  --method PDE-FIND \
  --observations runs/transport/transport/observations.npz \
  --output runs/transport/pde_find.json
```

Available estimators are `PDE-FIND`, `STLSQ`, `OMP` and `LASSO`. Their grids
follow the frozen transport protocol recorded in
`transport_protocol.json`. The adapter reads observations
only and never uses a reference equation or a result archive.

The compressible-flow comparison is registered in
[`compressible_flow_protocol.json`](compressible_flow_protocol.json). It records
the three-grid split, the 279-dimensional operator space and the five estimator
grids used by the paper. The adapter registry is in
[`adapter_manifest.json`](adapter_manifest.json).
