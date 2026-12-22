"""Observation generators for scalar transport and prescribed velocity profiles."""

from .flux import generate_conditions as generate_flux
from .transport import generate_conditions as generate_transport

__all__ = ["generate_flux", "generate_transport"]
