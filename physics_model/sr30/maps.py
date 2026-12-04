"""Compressor and turbine maps.

Two things are worth knowing about the map interpolation:

* it is a tensor-product cubic spline with not-a-knot
  end conditions that **extrapolates** outside the grid (the model does run
  below ``beta_t = 0``).
* The map matrices are stored as ``(corrected speed) x (beta)``, while
  the interpolant takes them as ``Z`` with ``X = beta`` and ``Y = speed``.  The
  orientation swap below is therefore deliberate.

``scipy.interpolate.RectBivariateSpline`` is *not* usable here: FITPACK builds
it on clamped knots, so it holds the boundary value outside the grid.  Instead a
tensor-product spline is built once from not-a-knot ``CubicSpline`` pieces and
reduced to a precomputed linear operator, so one evaluation costs a few
microseconds instead of a spline construction.  It equals sequential
interpolation (a spline along x for each grid row, then a spline along y),
extrapolation included.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.interpolate import CubicSpline

from ._tabledata import (
    BETA_C,
    BETA_T,
    EFF_C,
    EFF_T,
    M_DOT_C,
    M_DOT_T,
    N_C,
    N_T,
    PI_C,
    PI_T,
)

__all__ = [
    "ScaledMaps",
    "MapDesignPoint",
    "build_scaled_maps",
    "interp2_spline",
    "design_point_beta",
    "design_point_speed",
]

#: Location of the engine design point inside the Gasturb maps.
DESIGN_BETA = 0.5
DESIGN_SPEED = 1.0


class _AxisSpline:
    """Not-a-knot cubic spline as a precomputed linear operator on the data.

    For a query ``xq`` the spline value is ``w(xq) @ y``; ``w`` is obtained from
    the piecewise-polynomial coefficients (one 4xN block per interval) that are
    built once by interpolating the unit vectors.  Queries outside the grid use
    the first/last polynomial, (not-a-knot extrapolation).
    """

    __slots__ = ("_x", "_blocks")

    def __init__(self, x):
        x = np.ascontiguousarray(np.asarray(x, dtype=float))
        n = x.size
        unit = np.eye(n)
        pieces = np.stack(
            [
                CubicSpline(x, unit[j], bc_type="not-a-knot", extrapolate=True).c
                for j in range(n)
            ]
        )  # (n, 4, n-1)
        # blocks[k, d, j] = coefficient of dx**d in interval k (PPoly stores the
        # coefficients highest-degree first, so the degree axis is reversed).
        self._blocks = np.ascontiguousarray(
            np.transpose(pieces, (2, 1, 0))[:, ::-1, :]
        )
        self._x = x

    def weights(self, xq: float) -> np.ndarray:
        if not np.isfinite(xq):
            # NaN inputs propagate (and the solver relies on
            # that to diverge instead of returning a plausible value).
            return np.full(self._x.size, np.nan)
        x = self._x
        if xq <= x[0]:
            k = 0
        elif xq >= x[-1]:
            k = x.size - 2
        else:
            k = int(np.searchsorted(x, xq)) - 1
        dx = xq - x[k]
        powers = np.array((1.0, dx, dx * dx, dx * dx * dx))
        return powers @ self._blocks[k]


class _Grid:
    """An (x, y) grid with cached last-query weights shared by all its maps."""

    __slots__ = ("x_axis", "y_axis", "_key", "_weights")

    def __init__(self, x, y):
        self.x_axis = _AxisSpline(x)
        self.y_axis = _AxisSpline(y)
        self._key = None
        self._weights = None

    def weights(self, xq: float, yq: float):
        key = (xq, yq)
        if key != self._key:
            self._weights = (self.x_axis.weights(xq), self.y_axis.weights(yq))
            self._key = key
        return self._weights


class _TensorMap:
    __slots__ = ("_grid", "_z")

    def __init__(self, grid: _Grid, z):
        self._grid = grid
        self._z = np.ascontiguousarray(np.asarray(z, dtype=float))

    def __call__(self, xq: float, yq: float) -> float:
        wx, wy = self._grid.weights(xq, yq)
        return float(wy @ (self._z @ wx))


def interp2_spline(x, y, z, xq: float, yq: float) -> float:
    """One-shot 2-D spline interpolation ``z(yq, xq)`` (rows = y, columns = x)."""
    return _TensorMap(_Grid(x, y), z)(xq, yq)


def design_point_beta() -> float:
    return DESIGN_BETA


def design_point_speed() -> float:
    return DESIGN_SPEED


@dataclass(frozen=True)
class MapDesignPoint:
    """Unscaled map values at the Gasturb design point ``(beta=0.5, N=1)``."""

    prc: float
    m_dot: float
    eff: float


@dataclass
class ScaledMaps:
    """Maps rescaled so that they pass through the engine design point."""

    beta_c: np.ndarray
    n_c: np.ndarray
    prc: np.ndarray
    m_dot_c: np.ndarray
    eff_c: np.ndarray
    beta_t: np.ndarray
    n_t: np.ndarray
    prt: np.ndarray
    m_dot_t: np.ndarray
    eff_t: np.ndarray
    compressor_design: MapDesignPoint
    turbine_design: MapDesignPoint
    _c_grid: _Grid = field(init=False, repr=False, compare=False)
    _t_grid: _Grid = field(init=False, repr=False, compare=False)
    _c_prc: _TensorMap = field(init=False, repr=False, compare=False)
    _c_mdot: _TensorMap = field(init=False, repr=False, compare=False)
    _c_eff: _TensorMap = field(init=False, repr=False, compare=False)
    _t_prt: _TensorMap = field(init=False, repr=False, compare=False)
    _t_mdot: _TensorMap = field(init=False, repr=False, compare=False)
    _t_eff: _TensorMap = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        self._c_grid = _Grid(self.beta_c, self.n_c)
        self._t_grid = _Grid(self.beta_t, self.n_t)
        self._c_prc = _TensorMap(self._c_grid, self.prc)
        self._c_mdot = _TensorMap(self._c_grid, self.m_dot_c)
        self._c_eff = _TensorMap(self._c_grid, self.eff_c)
        self._t_prt = _TensorMap(self._t_grid, self.prt)
        self._t_mdot = _TensorMap(self._t_grid, self.m_dot_t)
        self._t_eff = _TensorMap(self._t_grid, self.eff_t)

    def compressor(self, beta: float, corrected_speed: float):
        """Return ``(pressure ratio, corrected mass flow, efficiency)``."""
        return (
            self._c_prc(beta, corrected_speed),
            self._c_mdot(beta, corrected_speed),
            self._c_eff(beta, corrected_speed),
        )

    def turbine(self, beta: float, corrected_speed: float):
        """Return ``(expansion ratio, corrected mass flow, efficiency)``."""
        return (
            self._t_prt(beta, corrected_speed),
            self._t_mdot(beta, corrected_speed),
            self._t_eff(beta, corrected_speed),
        )


def _unscaled_design_values():
    prc = interp2_spline(BETA_C, N_C, PI_C, DESIGN_BETA, DESIGN_SPEED)
    m_dot = interp2_spline(BETA_C, N_C, M_DOT_C, DESIGN_BETA, DESIGN_SPEED)
    eff = interp2_spline(BETA_C, N_C, EFF_C, DESIGN_BETA, DESIGN_SPEED)

    prt = interp2_spline(BETA_T, N_T, PI_T, DESIGN_BETA, DESIGN_SPEED)
    m_dot_t = interp2_spline(BETA_T, N_T, M_DOT_T, DESIGN_BETA, DESIGN_SPEED)
    eff_t = interp2_spline(BETA_T, N_T, EFF_T, DESIGN_BETA, DESIGN_SPEED)
    return (
        MapDesignPoint(prc, m_dot, eff),
        MapDesignPoint(prt, m_dot_t, eff_t),
    )


def build_scaled_maps(
    *,
    m_dot_des: float,
    eta_c_des: float,
    comp_ratio_des: float,
    T1_o_des: float,
    P1_o_des: float,
    m_dot_t_des: float,
    eta_t_des: float,
    pai_t_des: float,
    T3_o_des: float,
    P3_o_des: float,
) -> ScaledMaps:
    """Rescale the Gasturb maps onto the SR-30 design point."""
    (c_des, t_des) = _unscaled_design_values()

    # The map uses the fixed reference state 288.15 K / 101325 Pa here (the
    # commented-out lines using T_o / P_o are *not* what runs).
    m_dot_c = (
        (m_dot_des * np.sqrt(T1_o_des / 288.15) / (P1_o_des / 101325.0)) / c_des.m_dot
    ) * M_DOT_C
    eff_c = (eta_c_des / c_des.eff) * EFF_C
    prc = (((comp_ratio_des - 1.0) / (c_des.prc - 1.0)) * (PI_C - 1.0)) + 1.0

    m_dot_t = (
        (m_dot_t_des * np.sqrt(T3_o_des / 288.15) / (P3_o_des / 101325.0)) / t_des.m_dot
    ) * M_DOT_T
    eff_t = (eta_t_des / t_des.eff) * EFF_T
    prt = (((pai_t_des - 1.0) / (t_des.prc - 1.0)) * (PI_T - 1.0)) + 1.0

    return ScaledMaps(
        beta_c=np.asarray(BETA_C, dtype=float),
        n_c=np.asarray(N_C, dtype=float),
        prc=prc,
        m_dot_c=m_dot_c,
        eff_c=eff_c,
        beta_t=np.asarray(BETA_T, dtype=float),
        n_t=np.asarray(N_T, dtype=float),
        prt=prt,
        m_dot_t=m_dot_t,
        eff_t=eff_t,
        compressor_design=c_des,
        turbine_design=t_des,
    )
