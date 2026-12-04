"""Specific-heat tables of air and combustion gas.

Cp is interpolated *piecewise linearly* in temperature.  Outside the tabulated
range the result is ``NaN`` rather than a clamped value, on purpose: the
component-matching solver then fails visibly instead of silently producing a
plausible-looking number.
"""

from __future__ import annotations

import numpy as np

from ._tabledata import CP_AIR, CP_AIR_T, CP_GAS, CP_GAS_T

__all__ = ["cp_air", "cp_gas", "CP_AIR_RANGE", "CP_GAS_RANGE"]

_CP_AIR_T = np.asarray(CP_AIR_T, dtype=float)
_CP_AIR = np.asarray(CP_AIR, dtype=float)
_CP_GAS_T = np.asarray(CP_GAS_T, dtype=float)
_CP_GAS = np.asarray(CP_GAS, dtype=float)

CP_AIR_RANGE = (float(_CP_AIR_T[0]), float(_CP_AIR_T[-1]))
CP_GAS_RANGE = (float(_CP_GAS_T[0]), float(_CP_GAS_T[-1]))


def _interp1_linear_nan(x: np.ndarray, y: np.ndarray, xq):
    return np.interp(xq, x, y, left=np.nan, right=np.nan)


def cp_air(T_ca):
    """Specific heat of air [J/(kg K)] at temperature ``T_ca`` [K]."""
    value = _interp1_linear_nan(_CP_AIR_T, _CP_AIR, T_ca)
    return float(value) if np.isscalar(T_ca) or np.ndim(T_ca) == 0 else value


def cp_gas(Tcg):
    """Specific heat of combustion gas [J/(kg K)] at temperature ``Tcg`` [K]."""
    value = _interp1_linear_nan(_CP_GAS_T, _CP_GAS, Tcg)
    return float(value) if np.isscalar(Tcg) or np.ndim(Tcg) == 0 else value
