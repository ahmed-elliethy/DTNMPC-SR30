"""Component matching: one cycle evaluation plus the numerical Jacobian.

Two variants: three unknowns ``[beta_c, reIN_c, beta_t]`` (transient step) and
two unknowns ``[beta_c, beta_t]`` at a fixed shaft speed.

Both evaluate the cycle four (or three) times with a
forward-difference perturbation and return the *last* evaluation's outputs
together with ``f``/``J``.  That last-evaluation quirk is preserved, because the
reported pressure/temperature vector depends on it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicSpline

from .config import AmbientState, EngineConfig
from .maps import ScaledMaps

__all__ = [
    "CyclePoint",
    "evaluate_cycle",
    "jacobian_gf_demand",
    "jacobian_gf_demand_tr",
    "CD_TABLE_SPEED",
    "CD_TABLE_VALUE",
]

#: Nozzle discharge-coefficient schedule (identical in both Jacobians).
CD_TABLE_SPEED = np.array([40000.0, 45000.0, 50000.0, 60000.0, 70000.0, 77500.0, 87000.0])
CD_TABLE_VALUE = np.array([1.00, 0.98, 0.94, 0.84, 0.80, 0.72, 0.70])

_CD_SPLINE = CubicSpline(CD_TABLE_SPEED, CD_TABLE_VALUE, extrapolate=True)


@dataclass
class CyclePoint:
    """Every intermediate quantity of one component-matching evaluation."""

    beta_c: float = 0.0
    beta_t: float = 0.0
    reIN_c: float = 0.0
    PRc: float = 0.0
    corr_m1: float = 0.0
    EFF: float = 0.0
    T1_o: float = 0.0
    P1_o: float = 0.0
    m1: float = 0.0
    N: float = 0.0
    P2_o: float = 0.0
    T2_o: float = 0.0
    m2: float = 0.0
    CPower: float = 0.0
    T3_o: float = 0.0
    P3_o: float = 0.0
    fuel_air_ratio: float = 0.0
    m3_calc: float = 0.0
    corr_m3_calc: float = 0.0
    reIN_T: float = 0.0
    TPR: float = 0.0
    corr_m3_map: float = 0.0
    TEFF: float = 0.0
    P4_o: float = 0.0
    T4_o: float = 0.0
    m3_map: float = 0.0
    TPower: float = 0.0
    T5_o: float = 0.0
    P5_o: float = 0.0
    P_5: float = 0.0
    T_5: float = 0.0
    C_5: float = 0.0
    m_dot_5: float = 0.0
    rho_5: float = 0.0
    cd: float = 0.0
    m4_nozz: float = 0.0
    corr_m4_nozz: float = 0.0
    corr_m4_calc: float = 0.0
    V: float = 0.0
    Thrust: float = 0.0
    a_5: float = 0.0
    M_5: float = 0.0
    SFC: float = 0.0
    delta_c: float = 0.0
    delta_t: float = 0.0
    delta_power: float = 0.0
    MassError: float = 0.0
    choked: bool = False


def _nozzle_discharge_coefficient(n_rpm: float) -> float:
    cd = float(_CD_SPLINE(n_rpm))
    if n_rpm < 60000.0:
        cd = cd * (1.0 + 0.15 * (60000.0 - n_rpm) / 20000.0)
    return cd


def evaluate_cycle(
    cfg: EngineConfig,
    maps: ScaledMaps,
    amb: AmbientState,
    gf: float,
    beta_c: float,
    beta_t: float,
    *,
    rein_c: float | None = None,
    rpm: float | None = None,
) -> CyclePoint:
    """Evaluate one operating point of the engine.

    Exactly one of ``rein_c`` (corrected speed as an unknown) or ``rpm`` (shaft
    speed known, corrected speed derived) must be supplied.  ``rpm`` selects the
    two-unknown formulation used for the transient.
    """
    if (rein_c is None) == (rpm is None):
        raise ValueError("pass exactly one of rein_c= or rpm=")

    gamma = cfg.gamma
    gamma_dash = cfg.gamma_dash
    T_amb = amb.T_amb
    P_amb = amb.P_amb

    # --- intake -------------------------------------------------------------
    C = (gamma - 1.0) / gamma
    T1_o = amb.T_o
    P1_o = P_amb * (1.0 + cfg.eta_in_des * ((gamma - 1.0) / 2.0) * cfg.M**2) ** (1.0 / C)

    # --- compressor ---------------------------------------------------------
    if rpm is None:
        reIN_c = float(rein_c)
        PRc, corr_m1, EFF = maps.compressor(beta_c, reIN_c)
        N = (reIN_c * (cfg.N_des / np.sqrt(T_amb))) * np.sqrt(T1_o)
    else:
        N = float(rpm)
        reIN_c = N / ((cfg.N_des / np.sqrt(T_amb)) * np.sqrt(T1_o))
        PRc, corr_m1, EFF = maps.compressor(beta_c, reIN_c)

    m1 = corr_m1 * ((P1_o / P_amb) / np.sqrt(T1_o / T_amb))
    P2_o = PRc * P1_o
    X = (T1_o / EFF) * (PRc**C - 1.0)
    T2_o = X + T1_o
    m2 = m1  # no bleed
    CPower = m2 * (cfg.Cp * T2_o - cfg.Cp * T1_o)

    # --- combustion chamber -------------------------------------------------
    T3_o = (m2 * cfg.Cp * T2_o + cfg.eta_cc_des * cfg.LHV * gf) / (
        (m2 + gf) * cfg.Cp_dash
    )
    P3_o = cfg.segma_cc_des * P2_o
    fuel_air_ratio = gf / m2
    m3_calc = m2 + gf
    corr_m3_calc = (m3_calc * np.sqrt(T3_o / T_amb)) / (P3_o / P_amb)

    # --- turbine ------------------------------------------------------------
    reIN_T = (N / np.sqrt(T3_o)) / (cfg.N_des / np.sqrt(cfg.T3_o_des))
    TPR, corr_m3_map, TEFF = maps.turbine(beta_t, reIN_T)
    P4_o = P3_o / TPR
    T4_o = T3_o * (1.0 - (TEFF * (1.0 - (1.0 / TPR) ** ((gamma_dash - 1.0) / gamma_dash))))
    m3_map = corr_m3_map * (P3_o / P_amb) / np.sqrt(T3_o / T_amb)
    TPower = m3_calc * cfg.eta_mech * (cfg.Cp_dash * T3_o - cfg.Cp_dash * T4_o)

    # --- exit nozzle (convergent) -------------------------------------------
    T5_o = T4_o
    P5_o = P4_o * 0.99

    pi_n = P4_o / P_amb
    pi_n_cr = 1.0 / (
        1.0
        - ((gamma_dash - 1.0) / (cfg.eta_EN_des * (gamma_dash + 1.0)))
    ) ** (gamma_dash / (gamma_dash - 1.0))

    P_5 = P_amb
    T_5 = T4_o
    C_5 = 0.0
    m_dot_5 = 0.0
    choked = pi_n >= pi_n_cr

    if not choked:
        T_5 = T4_o - (
            T4_o
            * cfg.eta_EN_des
            * (1.0 - (P_5 / P4_o) ** ((gamma_dash - 1.0) / gamma_dash))
        )
        C_5 = np.sqrt(2.0 * cfg.Cp_dash * (T4_o - T_5))
        m_dot_5 = (
            (P_5 / np.sqrt(cfg.R_dash * T_5))
            * cfg.An
            * (P_5 / P4_o) ** (1.0 / gamma_dash)
            * np.sqrt(
                (2.0 * gamma_dash / (gamma_dash - 1.0))
                * (1.0 - (P_5 / P4_o) ** ((gamma_dash - 1.0) / gamma_dash))
            )
        )
    else:
        T_5 = (2.0 / (gamma_dash + 1.0)) * T4_o
        P_5 = P4_o * (1.0 / pi_n_cr)
        C_5 = np.sqrt(gamma_dash * cfg.R_dash * T_5)
        m_dot_5 = (
            (P_5 / np.sqrt(cfg.R_dash * T_5))
            * cfg.An
            * np.sqrt(
                gamma_dash * (2.0 / (gamma_dash + 1.0)) ** ((gamma_dash + 1.0) / (gamma_dash - 1.0))
            )
        )

    V = cfg.M * np.sqrt(gamma * cfg.R * T_amb)
    Thrust = m1 * (C_5 - V)
    a_5 = np.sqrt(gamma_dash * cfg.R_dash * T_5)
    M_5 = C_5 / a_5
    SFC = (3600.0 * cfg.Cp_dash * (T3_o - T2_o)) / (cfg.eta_cc_des * cfg.LHV * C_5)

    corr_m4_calc = corr_m3_map * np.sqrt(T4_o / T3_o) * (P3_o / P4_o)
    rho_5 = P_5 / (cfg.R_dash * T_5)
    cd = _nozzle_discharge_coefficient(N)
    m4_nozz = rho_5 * C_5 * cfg.An * cd
    corr_m4_nozz = m4_nozz * np.sqrt(T4_o / T_amb) / (P4_o / P_amb)

    return CyclePoint(
        beta_c=beta_c,
        beta_t=beta_t,
        reIN_c=reIN_c,
        PRc=PRc,
        corr_m1=corr_m1,
        EFF=EFF,
        T1_o=T1_o,
        P1_o=P1_o,
        m1=m1,
        N=N,
        P2_o=P2_o,
        T2_o=T2_o,
        m2=m2,
        CPower=CPower,
        T3_o=T3_o,
        P3_o=P3_o,
        fuel_air_ratio=fuel_air_ratio,
        m3_calc=m3_calc,
        corr_m3_calc=corr_m3_calc,
        reIN_T=reIN_T,
        TPR=TPR,
        corr_m3_map=corr_m3_map,
        TEFF=TEFF,
        P4_o=P4_o,
        T4_o=T4_o,
        m3_map=m3_map,
        TPower=TPower,
        T5_o=T5_o,
        P5_o=P5_o,
        P_5=P_5,
        T_5=T_5,
        C_5=C_5,
        m_dot_5=m_dot_5,
        rho_5=rho_5,
        cd=cd,
        m4_nozz=m4_nozz,
        corr_m4_nozz=corr_m4_nozz,
        corr_m4_calc=corr_m4_calc,
        V=V,
        Thrust=Thrust,
        a_5=a_5,
        M_5=M_5,
        SFC=SFC,
        delta_c=T2_o - T1_o,
        delta_t=T3_o - T4_o,
        delta_power=TPower - CPower,
        MassError=100.0 * (m3_calc - m3_map) / m3_map,
        choked=choked,
    )


def _mass_residual(p: CyclePoint) -> float:
    return (p.corr_m3_calc - p.corr_m3_map) / p.corr_m3_calc


def _nozzle_residual(p: CyclePoint) -> float:
    return (p.corr_m4_calc - p.corr_m4_nozz) / p.corr_m4_calc


def jacobian_gf_demand(
    cfg: EngineConfig,
    maps: ScaledMaps,
    amb: AmbientState,
    gf: float,
    x,
) -> tuple[np.ndarray, np.ndarray, CyclePoint]:
    """Three-unknown steady-state Jacobian: ``[beta_c, reIN_c, beta_t]``."""
    x = np.asarray(x, dtype=float).ravel()
    ep = np.array([1e-2 * abs(x[0]), 1e-5 * abs(x[1]), 1e-2 * abs(x[2])])

    F = np.zeros((3, 4))
    point = None
    for count in range(4):
        bc = x[0] + (ep[0] if count == 1 else 0.0)
        rein = x[1] + (ep[1] if count == 2 else 0.0)
        bt = x[2] + (ep[2] if count == 3 else 0.0)
        point = evaluate_cycle(cfg, maps, amb, gf, bc, bt, rein_c=rein)
        F[0, count] = _mass_residual(point)
        F[1, count] = (point.TPower - point.CPower) / point.TPower
        F[2, count] = _nozzle_residual(point)

    f = F[:, 0].copy()
    J = np.zeros((3, 3))
    with np.errstate(divide="ignore", invalid="ignore"):
        for i in range(3):
            for j in range(3):
                J[i, j] = (F[i, j + 1] - F[i, 0]) / (1.0 * ep[j])
    return f, J, point


def jacobian_gf_demand_tr(
    cfg: EngineConfig,
    maps: ScaledMaps,
    amb: AmbientState,
    gf: float,
    rpm: float,
    x,
) -> tuple[np.ndarray, np.ndarray, CyclePoint]:
    """Two-unknown Jacobian at fixed shaft speed: ``[beta_c, beta_t]``."""
    x = np.asarray(x, dtype=float).ravel()
    ep = np.array([1e-2 * abs(x[0]), 1e-2 * abs(x[1])])

    F = np.zeros((2, 3))
    point = None
    for count in range(3):
        bc = x[0] + (ep[0] if count == 1 else 0.0)
        bt = x[1] + (ep[1] if count == 2 else 0.0)
        point = evaluate_cycle(cfg, maps, amb, gf, bc, bt, rpm=rpm)
        F[0, count] = _mass_residual(point)
        F[1, count] = _nozzle_residual(point)

    f = F[:, 0].copy()
    J = np.zeros((2, 2))
    with np.errstate(divide="ignore", invalid="ignore"):
        for i in range(2):
            for j in range(2):
                J[i, j] = (F[i, j + 1] - F[i, 0]) / (1.0 * ep[j])
    return f, J, point
