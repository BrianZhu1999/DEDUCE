import argparse
import hashlib
import json
import time
from pathlib import Path

import h5py
import numpy as np

NAMES = ("rho", "u", "v", "w", "p", "T", "E")

def initial(x, y, z):
    """Evaluate the frozen C initial condition from configs/initial_c.json."""
    spec_path = Path(__file__).resolve().parents[1] / "configs" / "initial_c.json"
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    coords = (x, y, z)
    shape = np.broadcast_shapes(*(np.shape(q) for q in coords))

    def series(name, component=None):
        base = spec["base"][name]
        if component is not None:
            base = base[component]
        value = np.full(shape, base, dtype=np.float64)
        for mode in spec[name]:
            amplitude = mode["amplitude"] if component is None else mode["amplitude"][component]
            if amplitude:
                angle = sum(k * q for k, q in zip(mode["k"], coords, strict=True)) + mode["phase"]
                value += amplitude * {"cos": np.cos, "sin": np.sin}[mode["trig"]](angle)
        return value

    rho, temperature = series("rho"), series("T")
    u, v, w = (series("velocity", i) for i in range(3))
    material = spec["physical_parameters"]
    pressure = rho * material["R"] * temperature
    energy = pressure / (material["gamma"] - 1) + rho * (u * u + v * v + w * w) / 2
    return dict(rho=rho, u=u, v=v, w=w, p=pressure, T=temperature, E=energy)

def convert(directory, n):
    started = time.perf_counter()
    run = json.loads((directory / f"run{n}.json").read_text())
    paths = sorted(Path(run["raw_path"]).glob("*.h5"))
    assert len(paths) == 61, len(paths)
    temp = directory / f"fields{n}.partial"
    final = directory / f"fields{n}.h5"
    extrema = {k: [float("inf"), -float("inf")] for k in NAMES}
    checks = []
    errors = {}
    t = []
    with h5py.File(temp, "w") as f:
        f.attrs.update(dict(mu=.08, kappa=.10, gamma=5/3, R=1., bulk_viscosity=0., periodic=True,
                            domain_length=2*np.pi, grid=n, axis_order="t,x,y,z", solver="JAX-Fluids", trajectory="c"))
        for k in NAMES:
            f.create_dataset(k, (61,n,n,n), dtype="f8", chunks=(1,n,n,n), compression="lzf", shuffle=True)
        for j, path in enumerate(paths):
            with h5py.File(path) as raw:
                t.append(float(raw["time"][()]))
                vel = raw["primitives/velocity"][:]
                data = dict(zip(NAMES, [raw["primitives/density"][:], vel[...,0], vel[...,1], vel[...,2],
                             raw["primitives/pressure"][:], raw["primitives/temperature"][:],
                             raw["conservatives/energy"][:]]))
                for k in NAMES:
                    assert data[k].dtype == np.float64
                    data[k] = data[k].transpose(2,1,0)
                    assert np.isfinite(data[k]).all()
                    extrema[k][0] = min(extrema[k][0], float(data[k].min()))
                    extrema[k][1] = max(extrema[k][1], float(data[k].max()))
                    f[k][j] = data[k]
                if j == 0:
                    coords = [raw["domain/grid"+a.upper()][:] for a in "xyz"]
                    for a, arr in zip("xyz", coords):
                        f[a] = arr
                    xyz = np.meshgrid(*coords, indexing="ij", sparse=True)
                    exact = initial(*xyz)
                    errors = {k:float(np.max(np.abs(data[k] - exact[k]))) for k in NAMES}
                    assert max(errors.values()) < 2e-14, errors
                rho, u, v, w, p, T, E = (data[k] for k in NAMES)
                cons = [rho, rho*u, rho*v, rho*w, E]
                checks.append([a.mean() for a in cons])
        assert max(abs(np.asarray(t) - .004*np.arange(61))) < 3e-14, t
        assert extrema["p"][0] > 0 and extrema["rho"][0] > 0 and extrema["T"][0] > 0
        f["t"] = np.asarray(t)
    temp.replace(final)
    mean_cons = np.asarray(checks)
    with open(final,"rb") as inp:
        h = hashlib.sha256()
        for chunk in iter(lambda: inp.read(1024 * 1024), b""):
            h.update(chunk)
        digest = h.hexdigest()
    receipt = dict(solver=run, shape=[61,n,n,n], time_start=t[0], time_end=t[-1],
                   max_time_deviation=float(max(abs(np.asarray(t) - .004*np.arange(61)))),
                   first_frame_max_abs_error=errors, extrema=extrema, fields_sha256=digest,
                   integral_order=["rho","rho*u","rho*v","rho*w","E"], raw_axes="z,y,x,components",
                   max_abs_integral_drift=(np.max(abs(mean_cons-mean_cons[0]),axis=0)*(2*np.pi)**3).tolist(),
                   export_seconds=time.perf_counter()-started, bytes=final.stat().st_size)
    (directory/f"receipt{n}.json").write_text(json.dumps(receipt, indent=2))
    print(json.dumps(receipt))

if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("grid", choices=(24,48,96), type=int)
    parser.add_argument("--directory", default=".")
    args=parser.parse_args()
    convert(Path(args.directory).resolve(), args.grid)
