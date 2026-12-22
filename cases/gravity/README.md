# Numerical relativity

The dust cosmology uses a periodic box of side 1821 Mpc. Each resolution
samples the same 192 spatial sites at two proper times. At each time 128 sites
enter equation selection and 64 sites measure the residual of each fitted
model. Run the commands below from the repository root on Linux with
NumPy, SciPy, h5py, mpmath and opt_einsum. Use a new output directory for each
run. The numerical kernels use extended precision on x86-64 Linux.

## Select equations

```bash
python cases/gravity/discover.py --output runs/gravity
```

The four second-order and three fourth-order arrays in [designs](designs)
contain the measured tensors at 384 spacetime points, their coordinates and
the spatial split. Each row of `X` stores the 16 components of every tensor
in a common orthonormal frame. The two fits use different column orders:

- Second order: Einstein tensor, metric, negative stress-energy tensor and
  metric times the stress-energy trace. All 15 nonempty subsets are fitted on
  grids of side 16, 32, 64 and 128.
- Fourth order: metric, four thirds of the Einstein tensor, two fourth-order
  geometric tensors, stress-energy tensor and metric times its trace. The
  seven-frame derivative stencil gives three grids of side 32, 64 and 128.
  The search evaluates all 63 nonempty subsets.

`second/models.json` and `fourth/models.json` report the surviving joint
models. A mask sets bit *j* when column *j* is present, starting at bit zero.
`second/fits/index.json` and `fourth/fits.json` contain the coefficients and
residuals for individual times and the joint fit. Each `classifications.csv`
records the decision on removing one term with the other coefficients refitted.
The joint fit retains the Einstein tensor, metric and matter at second order.
Fourteen models remain compatible with the fourth-order observations.

## Build designs from fields

```bash
python cases/gravity/assemble.py --grid 32 \
    --fields runs/dust/n32/evolution/fields/global_fields.h5 \
    --output runs/reconstructed
```

Run this command for each grid, changing both the grid size and input path,
then pass `--inputs runs/reconstructed` to `discover.py`. The field reader
expects arrays `g` and `T_matter` in time, z, y, x, component order. The ten
components are 00, 01, 02, 03, 11, 12, 13, 22, 23, 33. File coordinates are
`time`, `x`, `y`, `z` and `iteration`. Keep the sibling `frames` directory
beside `fields` when moving the virtual HDF5 dataset.

The second-order operator library expands 731 component polynomials.
The fourth-order catalogue gives the paired indices and rational weights of
838 canonical contractions. The assembly step reads the sample coordinates
and spatial split from `designs/second/n16.npz` and calculates all tensor
values from the input fields.

## Prepare the Einstein Toolkit

The [Einstein Toolkit](https://einsteintoolkit.org/) release ET_2026_05 uses
the following additional thorns, which are solver modules:

- [ICPertFLRW](https://github.com/robynlm/ICPertFLRW/tree/ae30c2a2219e2210a8e02f87e04f8525bc0e1c82)
  supplies the analytic perturbation.
- [CT_Dust](https://github.com/robynlm/ctthorns/tree/bb4f0cdd111069de105a6fb1e5515fd8fa5e7b28/CT_Dust)
  evolves pressureless matter.

Use two fresh Cactus source trees, one for each executable. Each needs MPI,
HDF5, FFTW3, GSL, a Fortran compiler and the thorns in
[configs/ThornList](configs/ThornList). Place CT_Dust under
`arrangements/CTThorns/CT_Dust` in each tree. Set `ICP` to the unmodified
ICPertFLRW source directory, `SEED` and `EVOLUTION` to the two absolute
Cactus paths, and `OPTIONS` to the absolute path to the Cactus compiler
options file for the target system.

```bash
G="$PWD/cases/gravity"
python "$G/prepare_toolkit.py" --source "$ICP" --mode seed \
    --destination "$SEED/arrangements/EinsteinInitialData/ICPertFLRW"
python "$G/prepare_toolkit.py" --source "$ICP" --mode evolution \
    --destination "$EVOLUTION/arrangements/EinsteinInitialData/ICPertFLRW"
make -C "$SEED" dustsupp-config PROMPT=no options="$OPTIONS" \
    LIBS="gsl gslcblas gfortran m crypt" THORNLIST_DIR="$G/configs" THORNLIST=ThornList
make -C "$SEED" dustsupp
make -C "$EVOLUTION" dustpair-config PROMPT=no options="$OPTIONS" \
    LIBS="gsl gslcblas gfortran m crypt" THORNLIST_DIR="$G/configs" THORNLIST=ThornList
make -C "$EVOLUTION" dustpair
```

The parameter files set the timestep factor through the Time thorn. The
evolution executable reads the corrected initial data from `initial.bin`
and extends the periodic cube to the ghost cells on each MPI rank.

## Generate the dust fields

```bash
python cases/gravity/generate_data.py \
    --seed-executable "$SEED/exe/cactus_dustsupp" \
    --evolution-executable "$EVOLUTION/exe/cactus_dustpair" \
    --grid 16 32 64 128 --output runs/dust
python cases/gravity/discover.py --inputs runs/dust/designs --output runs/dust-models
```

On each grid, four MPI ranks write the analytic seed at step zero.
A periodic vector Poisson iteration corrects the extrinsic curvature at fixed
trace. The Hamiltonian constraint then determines the dust density.
The evolution uses the corrected fields for 5, 10, 20 or 40 time steps as
the grid is refined. The pipeline checks the read-back of the initial data,
joins the MPI partitions, reconstructs the matter tensor and assembles the
design matrices. The 128 grid uses the top-level parameter files in
`configs`; the three coarser grids each have their own subdirectory.
