# Scalar transport at a single speed

For a spatially uniform velocity, the expressions `v u_x` and `(v u)_x` agree on each trajectory. A change of reference frame distinguishes a transport law from a fitted coefficient multiplying `u_x`.

Run these commands from the repository root:

```bash
python cases/transport/generate_data.py --config configs/transport.json --output runs/transport
python cases/transport/discover.py --data runs/transport --condition s60_000 --output runs/transport_equations
python baselines/transport_native.py --method Weak-SINDy --data runs/transport --condition s60_000 --output runs/baselines
```

The 15 conditions in Extended Data Fig. 1a comprise three noise levels at diffusivity 0.05 and four noise levels at each of three speeds at diffusivity 0.08. The initial field combines five Fourier modes with independent amplitudes and phases. Each archive gives `u` and `v` by trajectory, time and position, with 97 times and 64 periodic grid points. The fitting and validation groups in `metadata.json` contain three and four trajectories at diffusivity 0.05, and four and five at 0.08.

## Repeated trials

The fixed search compares ten candidate structures. The recursive search builds expressions from the fields and differential operators. Each search uses its own random streams and compares methods on the same observations within a trial.

```bash
python cases/transport/trial.py --protocol fixed --trial 0 --output runs/trials
python cases/transport/trial.py --protocol recursive --trial 0 --output runs/trials
```

Each search covers trial indices 0 to 719. For each speed (0.5, 1, 2), the four noise levels (0%, 1%, 5%, 10%) each have 60 draws. The draw index varies fastest. Each trial produces `observations.npz` and `selection.json` in its own directory. The fixed search also tests a reversed sign for the change of frame.
