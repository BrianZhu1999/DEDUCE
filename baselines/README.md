# Comparison methods

## Transport and flux

Use a generated case directory and its condition identifier. The scalar [parameter grids](transport_protocol.json) cover Weak-SINDy, E-WSINDy, SINDy-PI and the prescribed-profile PDE-FIND comparison.

```bash
python baselines/transport_native.py --method Weak-SINDy --data runs/transport --condition s60_000 --output runs/weak
python baselines/transport_native.py --method PDE-FIND --data runs/flux --condition flux1400 --output runs/pde_find
```

The [external methods](external/) use the same observation directories for WeakIdent, PIGP, SGA-PDE, DISCOVER and DeepMoD. Follow the installation instructions for each upstream project before running its adapter.

## Compressible flow

The [five regressors](compressible_flow_protocol.json) fit the reduced operator basis using three grids of flow A. Validation on flow B compares the fine-grid residual with the change in residual across grids. The selected coefficients are then evaluated on flow C.

```bash
python baselines/compressible_flow.py --analysis runs/flow/analysis --output runs/flow/regression
```

See the [flow environment](../docs/usage.md#compressible-flow) for dependencies.
