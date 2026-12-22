"""Cell-centred analytic initial states. C is defined by one frozen Fourier configuration."""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SPEC = json.loads((ROOT / 'configs/initial_c.json').read_bytes())


def c_at(x, y, z):
    coords = (x, y, z)
    shape = np.broadcast_shapes(*(np.shape(q) for q in coords))
    def series(name, component=None):
        base = SPEC['base'][name]
        value = np.full(shape, base if component is None else base[component], dtype=np.float64)
        for mode in SPEC[name]:
            amplitude = mode['amplitude'] if component is None else mode['amplitude'][component]
            if amplitude:
                angle = sum(k*q for k,q in zip(mode['k'],coords)) + mode['phase']
                value += amplitude * {'cos':np.cos,'sin':np.sin}[mode['trig']](angle)
        return value
    rho, T = series('rho'), series('T')
    u,v,w = (series('velocity',i) for i in range(3))
    material = SPEC['physical_parameters']
    p = rho * material['R'] * T
    E = p/(material['gamma']-1) + rho*(u*u+v*v+w*w)/2
    return dict(rho=rho,T=T,p=p,E=E,u=u,v=v,w=w)


def fields(label,n):
    axis=(np.arange(n,dtype=np.float64)+0.5)*(2*np.pi/n)
    coords=np.meshgrid(axis,axis,axis,indexing='ij',sparse=True)
    if label.upper()=='C':
        return c_at(*coords)
    if label.upper() not in ("A", "B"):
        raise ValueError("Expected flow A, B or C")
    if __package__:
        from . import export_fields_a, export_fields_b
    else:
        import export_fields_a, export_fields_b
    module = export_fields_a if label.upper() == "A" else export_fields_b
    return {k: np.broadcast_to(v, (n, n, n)) for k, v in module.initial(*coords).items()}
