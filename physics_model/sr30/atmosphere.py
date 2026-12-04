"""Standard atmosphere."""

from __future__ import annotations

import math

__all__ = ["standard_atmosphere"]

_SEA_LEVEL_T = 288.15
_SEA_LEVEL_P = 101325.0


def standard_atmosphere(M: float = 0.0, H: float = 0.0, gamma: float = 1.4):
    """Static and total conditions at flight Mach ``M`` and altitude ``H`` [km].

    Returns ``(T_o, P_o, P_amb, T_amb)``,
    including the hard switch at the 11 km tropopause.
    """
    if H < 11.0:
        T_amb = _SEA_LEVEL_T - 0.0065 * H
        P_amb = _SEA_LEVEL_P * (T_amb / _SEA_LEVEL_T) ** 5.2561
    else:
        T_amb = 216.69
        P_amb = 22632.0 * math.exp(1.733 - 0.000157 * H)

    ratio = 1.0 + 0.5 * (gamma - 1.0) * M * M
    T_o = T_amb * ratio
    P_o = P_amb * ratio ** (gamma / (gamma - 1.0))
    return T_o, P_o, P_amb, T_amb
