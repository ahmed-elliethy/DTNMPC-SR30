"""Reference shaft-speed trajectories (Section 5.1).

All references are piecewise constant, with segments of 50-100 samples and
set points drawn uniformly in [45,000, 80,000] rpm.  The random numbers come
from ``numpy.random.RandomState(seed).rand`` (Mersenne Twister), so every
trajectory is fully determined by its seed.
"""

from __future__ import annotations

import numpy as np

__all__ = ["matlab_round", "piecewise_reference", "paper_reference", "test_reference",
           "episode_reference"]


def matlab_round(x):
    """Round halves away from zero."""
    x = np.asarray(x, dtype=float)
    return np.sign(x) * np.floor(np.abs(x) + 0.5)


def _resample(base: np.ndarray, m: int) -> np.ndarray:
    """Stretch ``base`` to ``m`` samples (nearest-index resampling)."""
    idx = np.ceil(np.linspace(1, base.size, m) - 1e-9).astype(int) - 1
    return base[idx]


def piecewise_reference(seed: int, n_segments: int, length: int, lo: int = 45000,
                        span: int = 35000) -> np.ndarray:
    """Segments of 50-100 samples with values uniform in [lo, lo+span], stretched to ``length``."""
    rs = np.random.RandomState(seed)
    periods = matlab_round(50 + 50 * rs.rand(n_segments)).astype(int)
    values = matlab_round(lo + span * rs.rand(n_segments))
    base = np.repeat(values, periods)
    return _resample(base, length)


def paper_reference(seed: int, N0: float, settings, n_segments: int = 6) -> np.ndarray:
    """Test / online reference: ``n_segments`` raw segments of 50-100 samples.

    ``[N0 * ones(20), base, base[-1] * ones(Np + 1)]``, so the closed loop runs
    ``20 + len(base)`` steps.
    """
    s = settings
    rs = np.random.RandomState(seed)
    periods = matlab_round(50 + 50 * rs.rand(n_segments)).astype(int)
    values = matlab_round(s.ref_lo + s.ref_span * rs.rand(n_segments))
    base = np.repeat(values, periods)
    return np.concatenate([np.full(20, float(N0)), base, np.full(s.Np + 1, base[-1])])


def test_reference(N0: float, settings, seed: int | None = None) -> np.ndarray:
    """Test trajectory of the closed-loop comparison (seeds 4, 11, 12, 13, 14)."""
    s = settings
    seed = s.test_seed if seed is None else seed
    return paper_reference(seed, N0, s, s.episode_segments)


def episode_reference(episode: int, N0: float, settings) -> np.ndarray:
    """Reference of offline training episode ``episode`` (Algorithm 2)."""
    s = settings
    m = s.episode_length - 20 + s.Np + 1
    base = piecewise_reference(episode, s.episode_segments, m, s.ref_lo, s.ref_span)
    return np.concatenate([np.full(20, float(N0)), base])
