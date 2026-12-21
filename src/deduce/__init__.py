"""Public API for Deductive Equation Discovery Under Conservation and Equivariance (DEDUCE)."""

from .fields import (
    generate_transport,
    generate_flux,
    generate_compressible_flow_smoke,
    generate_gravity_smoke,
)
from .results import write_run_record
from .constraints import exact, expand, forced_zero, combine

__all__ = [
    "generate_transport",
    "generate_flux",
    "generate_compressible_flow_smoke",
    "generate_gravity_smoke",
    "write_run_record",
    "exact",
    "expand",
    "forced_zero",
    "combine",
]
