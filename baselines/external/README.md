# Scalar comparison methods

The adapters read the measured scalar, prescribed velocity, grid and trajectory groups from the [uniform-flow](../../cases/transport/README.md) or [prescribed-profile](../../cases/flux/README.md) experiment. Run each method from the DEDUCE repository root on Linux. The examples use `flux0013`, the slowly varying profile without measurement noise.

```bash
python cases/flux/generate_data.py --config configs/flux.json --output runs/flux
```

## WeakIdent and SGA-PDE

Point `--upstream` to the WeakIdent Python directory containing `model.py` and `utils/`, or the SGA-PDE repository containing `codes/configure.py`. Install each project's dependencies in its environment.

```bash
python baselines/external/run.py --method WeakIdent --upstream ../WeakIdent/WeakIdent-Python --data runs/flux --condition flux0013 --output runs/baselines
python baselines/external/run.py --method SGA-PDE --upstream ../SGA-PDE --data runs/flux --condition flux0013 --output runs/baselines
```

WeakIdent builds a weak feature matrix for each trajectory and selects a trimming threshold on the validation trajectories. SGA-PDE evolves a population of 20 expressions over 25 generations and evaluates the leading candidates on the validation trajectories.

## DeepMoD

Use the DeePyMoD_torch source tree containing `src/deepymod_torch/DeepMod.py`. The network uses CUDA with PyTorch 2.6.0 and TensorBoardX 2.6.2.2. Each training trajectory has a categorical input. Sampling divides 510 points for uniform flow or 512 points for prescribed profiles equally among training trajectories, rounding down within each trajectory.

```bash
python baselines/external/run.py --method DeepMoD --upstream ../DeePyMoD_torch --data runs/flux --condition flux0013 --output runs/baselines
```

## DISCOVER

Run the adapter in the DISCOVER environment with Python 3.7, TensorFlow 1.14.0, NumPy 1.21.6 and SciPy 1.7.3. Install the project dependencies and point `--upstream` to the directory containing `dso/dso/core_pde.py`. The search samples up to 3000 programs and ranks the fitted equations by their validation reward.

```bash
python baselines/external/run.py --method DISCOVER --upstream ../DISCOVER --data runs/flux --condition flux0013 --output runs/baselines
```

## PIGP

The implementation follows [Cohen, Beykal and Bollas](https://doi.org/10.1016/j.jcp.2024.113261) using DEAP 1.3.3 and CasADi 3.7.2. Each equation evolves the scalar from the measured initial state. The search fits signed coefficients by time integration, ranks equations by the Bayesian information criterion and compares the top ten on independent trajectories.

```bash
python baselines/external/run.py --method PIGP --data runs/flux --condition flux0013 --output runs/baselines
```

Each command creates `runs/baselines/<method>/<condition>/result.json`. Use a new output directory for a second run. The optional `--seconds` argument sets the search time limit.
