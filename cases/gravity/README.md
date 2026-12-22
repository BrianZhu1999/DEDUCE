# Gravity case

This case uses the Einstein Toolkit parameter files for the analytical
initial data and numerical-relativity evolution used in the manuscript. The
repository stores the initial-data and evolution parameter files and a runner
that records the exact command and output directory. The Einstein Toolkit
executable is the solver dependency.

Run on `super-server` from the repository root:

```bash
python cases/gravity/generate_data.py \
  --executable /path/to/cactus_dustsupp \
  --parameter-file cases/gravity/configs/initial.par \
  --output runs/gravity/initial --mpi 4 --launcher mpirun --cactus-level 3
```

The evolution uses `cases/gravity/configs/dust.par`. Model-selection,
convergence and term-amplitude records are in `manifests/results/`.
