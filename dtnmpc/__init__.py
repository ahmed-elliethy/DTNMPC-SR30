"""Dual-threaded neural-network MPC for the SR-30 gas turbine.

Offline training (Algorithms 1-2), concurrent online adaptation (Algorithm 3)
and the benchmark controllers, built on the ``sr30`` physics-based model.
"""

from . import _paths  # noqa: F401
from .config import H0, HD, HMAX, AdaptationSettings, CEMSettings, Health, Settings

__all__ = ["Settings", "Health", "CEMSettings", "AdaptationSettings", "H0", "HD", "HMAX"]
