"""Newton-Raphson component matching.

Damped Newton iteration with relaxation factors, a fixed tolerance and an
iteration cap; the number of iterations is reported in column 23 of
``Results``.
"""

from __future__ import annotations

import numpy as np

from .config import AmbientState, EngineConfig
from .maps import ScaledMaps
from .matching import CyclePoint, jacobian_gf_demand, jacobian_gf_demand_tr
from .results import Results

__all__ = [
    "newton_raphson_gf_demand",
    "newton_raphson_gf_demand_tr",
    "results_from_point",
    "MAX_ITERATIONS",
]

MAX_ITERATIONS = 200

#: Initial guesses of the matching iteration.
X_GUESS_DEFAULT = (0.5, 0.95, 0.6)
X_GUESS_LOW_FUEL = (0.5, 0.55, 0.001)
LOW_FUEL_THRESHOLD = 0.003


def _mldivide(J: np.ndarray, f: np.ndarray) -> np.ndarray:
    """Solve ``J x = f``; a singular matrix gives NaN instead of an error."""
    try:
        return np.linalg.solve(J, f)
    except np.linalg.LinAlgError:
        return np.full(np.shape(f), np.nan)


def results_from_point(point: CyclePoint, no_iteration: int, error: float) -> Results:
    """Pack a :class:`CyclePoint` into the 28-column result vector."""
    return Results(
        P1_o=point.P1_o,
        P2_o=point.P2_o,
        P3_o=point.P3_o,
        P4_o=point.P4_o,
        P5_o=point.P5_o,
        P_5=point.P_5,
        T1_o=point.T1_o,
        T2_o=point.T2_o,
        T3_o=point.T3_o,
        T4_o=point.T4_o,
        T_5=point.T_5,
        reIN_c=point.reIN_c,
        PRc=point.PRc,
        EFF=point.EFF,
        corr_m1=point.corr_m1,
        reIN_T=point.reIN_T,
        TPR=point.TPR,
        TEFF=point.TEFF,
        corr_m3_map=point.corr_m3_map,
        Thrust=point.Thrust,
        SFC=point.SFC,
        N=point.N,
        No_iteration=no_iteration,
        Error=error,
        delta_power=point.delta_power,
        TPower=point.TPower,
        CPower=point.CPower,
        MassError=point.MassError,
    )


def newton_raphson_gf_demand(
    cfg: EngineConfig,
    maps: ScaledMaps,
    amb: AmbientState,
    gf: float,
    x_guess,
    *,
    tolerance: float = 1e-5,
    relaxation: float = 0.9,
    relaxation_low_fuel: float = 0.5,
    max_iterations: int = MAX_ITERATIONS,
) -> tuple[np.ndarray, Results]:
    """Solve the steady state for ``[beta_c, reIN_c, beta_t]``."""
    x = np.array(x_guess[:3], dtype=float)
    f_old = np.zeros(3)

    k = 1
    point = None
    error = 0.0
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        while k < max_iterations:
            k += 1
            f, J, point = jacobian_gf_demand(cfg, maps, amb, gf, x)

            dx = _mldivide(J, f)
            if np.linalg.norm(f) > 1.2 * np.linalg.norm(f_old):
                dx = dx / 5.0

            relax = relaxation_low_fuel if gf <= LOW_FUEL_THRESHOLD else relaxation
            dx = relax * dx

            f_old = f
            x = x - dx

            error = float(np.linalg.norm(f))
            if error < tolerance:
                break

    amatrix = np.concatenate([x, [error]])
    return amatrix, results_from_point(point, k, error)


def newton_raphson_gf_demand_tr(
    cfg: EngineConfig,
    maps: ScaledMaps,
    amb: AmbientState,
    gf: float,
    rpm: float,
    x_guess,
    *,
    tolerance: float = 1e-3,
    relaxation: float = 0.9,
    relaxation_low_fuel: float = 0.1,
    max_iterations: int = MAX_ITERATIONS,
) -> tuple[np.ndarray, Results]:
    """Solve the matching problem for ``[beta_c, beta_t]`` at fixed ``rpm``."""
    x = np.array(x_guess[:2], dtype=float)
    f_old = np.zeros(2)

    k = 1
    point = None
    error = 0.0
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        while k < max_iterations:
            k += 1
            f, J, point = jacobian_gf_demand_tr(cfg, maps, amb, gf, rpm, x)

            dx = _mldivide(J, f)
            if np.linalg.norm(f) > 1.2 * np.linalg.norm(f_old):
                dx = dx / 5.0

            relax = relaxation_low_fuel if gf <= LOW_FUEL_THRESHOLD else relaxation
            dx = relax * dx

            f_old = f
            x = x - dx

            error = float(np.linalg.norm(f))
            if error < tolerance:
                break

    amatrix = np.concatenate([x, [error]])
    return amatrix, results_from_point(point, k, error)
