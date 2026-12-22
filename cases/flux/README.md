# Conservative transport with prescribed velocity profiles

For a spatially varying velocity `a(x)`, expanding the flux derivative `(a u)_x` gives two terms, `a u_x` and `a_x u`. Conservation couples their coefficients. DEDUCE estimates the common coefficient and the diffusivity from the observations.

Run these commands from the repository root:

```bash
python cases/flux/generate_data.py --config configs/flux.json --output runs/flux
python cases/flux/discover.py --data runs/flux --condition flux1399 --output runs/flux_equations
python baselines/transport_native.py --method PDE-FIND --data runs/flux --condition flux1400 --output runs/baselines
```

Extended Data Fig. 1b and Supplementary Tables S1 and S2 cover uniform, slowly varying and rapidly varying velocities at diffusivity 0.04. The three profiles correspond to `flux0012`, `flux0013` and `flux0014` at 0% noise, and `flux1398`, `flux1399` and `flux1400` at 1% noise.

The solver evolves cell averages on 512 periodic cells. Groups of four adjacent cells give 128 observations at each of 97 times. Each trajectory has separate seeds for its initial field and measurement noise. Noise scales with the root-mean-square amplitude of the clean trajectory.

Each `observations.npz` contains the measured scalar `u`, the prescribed velocity `a`, the clean field and the coordinates `x` and `t`. The first four trajectories enter the fit and the remaining five enter validation. The [per-condition results](../../manifests/results/flux_profiles.csv) list the coefficients of `a u_x`, `a_x u` and `u_xx` separately.
