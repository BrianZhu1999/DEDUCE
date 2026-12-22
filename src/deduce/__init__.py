"""Public API for Deductive Equation Discovery Under Conservation and Equivariance (DEDUCE)."""

from .fields import (
    generate_transport,
    generate_flux,
)
from .discovery import ConstraintCompiler, SharedExpressionCache, fit_implicit, fit_sparse, prescreen
from .results import write_run_record
from .constraints import exact, expand, forced_zero, combine

__all__ = [
    "generate_transport",
    "generate_flux",
    "ConstraintCompiler",
    "SharedExpressionCache",
    "fit_sparse",
    "fit_implicit",
    "prescreen",
    "write_run_record",
    "exact",
    "expand",
    "forced_zero",
    "combine",
]
