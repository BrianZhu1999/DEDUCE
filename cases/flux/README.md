# Variable-coefficient flux case

`generate_data.py` creates paired observations of `u(x,t)` and `a(x)` for the conservative equation

```text
u_t + (a u)_x = D u_xx.
```

The comparison in Extended Data Fig. 1b and Supplementary Tables S1 and S2 covers uniform, slowly varying and rapidly varying velocities at 0% and 1% noise, with `D = 0.04`.

From the repository root, run:

```bash
python cases/flux/generate_data.py --config configs/flux.json --output runs/flux
```

Each condition has its own `observations.npz`. The solver evolves cell averages on 512 periodic cells. Groups of four adjacent cells give 128 observations at each of 97 times. The first four trajectories are used for fitting and the remaining five for validation. Each trajectory has separate seeds for the initial field and measurement noise. Noise is scaled by the root-mean-square amplitude of the clean trajectory.

Use `u` and `a` as inputs. The archive also contains the clean field and coordinates `x` and `t`. The [per-condition results](../../manifests/results/flux_profiles.csv) list the coefficients of `a u_x`, `a_x u` and `u_xx` separately.
