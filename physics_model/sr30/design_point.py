"""Design-point calculation."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

from .cp import cp_air, cp_gas

__all__ = ["DesignPoint", "design_point_calculation"]

#: Order of the 21 design-point values returned by :meth:`DesignPoint.as_tuple`.
RETURN_ORDER = (
    "T_o",
    "P_o",
    "P1_o",
    "T1_o",
    "P2_o",
    "T2_o",
    "P3_o",
    "T3_o",
    "m_fuel",
    "T4_o",
    "P4_o",
    "pai_t",
    "T5_o",
    "P_5",
    "T_5",
    "C_5",
    "CPower",
    "TPower",
    "Thrust",
    "SFC",
    "m_dot_t",
)


@dataclass(frozen=True)
class DesignPoint:
    """Thermodynamic state at the engine design point."""

    # atmosphere
    T_o: float
    P_o: float
    P_amb: float
    T_amb: float
    # stations
    P1_o: float
    T1_o: float
    P2_o: float
    T2_o: float
    P3_o: float
    T3_o: float
    P4_o: float
    T4_o: float
    T5_o: float
    P_5: float
    T_5: float
    # performance
    m_fuel: float
    m_dot_t: float
    pai_t: float
    C_5: float
    CPower: float
    TPower: float
    Thrust: float
    SFC: float
    # gas properties evaluated at the design point
    Cp1: float
    Cp2: float
    Cp_dash3: float
    Cp_dash4: float
    gama1: float
    gama_dash3: float
    gama_dash4: float
    nozzle_choked: bool

    def as_tuple(self) -> tuple:
        """The 21 values in ``RETURN_ORDER``."""
        return tuple(getattr(self, name) for name in RETURN_ORDER)

    def as_dict(self) -> dict:
        return asdict(self)


def design_point_calculation(
    m_dot_des: float,
    M: float,
    P_amb: float,
    T_amb: float,
    gama_dash: float,
    gama: float,
    R: float,
    R_dash: float,
    Cp_dash,
    Cp,
    pi_d_des: float,
    P_o: float,
    T_o: float,
    comp_ratio_des: float,
    eta_c_des: float,
    segma_cc_des: float,
    T3_o_des: float,
    LHV: float,
    eta_cc_des: float,
    eta_t_des: float,
    eta_EN_des: float,
    eta_mech: float,
) -> DesignPoint:
    """Size the engine at its design point.

    ``Cp_dash`` and ``Cp`` are accepted for compatibility but,
    as in the original, the actual values come from the Cp tables.
    """
    del Cp_dash, Cp, gama_dash  # unused in the original as well

    # Through the intake
    P1_o = pi_d_des * P_o
    T1_o = T_o

    # Through the compressor
    P2_o = comp_ratio_des * P1_o
    Cp1 = cp_air(T1_o)
    gama1 = Cp1 / (Cp1 - R)
    C = (gama1 - 1.0) / gama1
    X = (T1_o / eta_c_des) * (comp_ratio_des**C - 1.0)
    T2_o = X + T1_o
    Cp2 = cp_air(T2_o)
    CPower = m_dot_des * (Cp2 * T2_o - Cp1 * T1_o)

    # Through the combustion chamber
    P3_o = P2_o * segma_cc_des
    Cp_dash3 = cp_gas(T3_o_des)
    f_des = (Cp_dash3 * T3_o_des - Cp2 * T2_o) / (eta_cc_des * LHV - Cp_dash3 * T3_o_des)
    m_fuel = f_des * m_dot_des

    # Through the turbine
    m_dot_t = m_fuel + m_dot_des
    T4_o = (1.0 / Cp_dash3) * (Cp_dash3 * T3_o_des - CPower / (m_dot_t * eta_mech))

    T4a_d = T3_o_des - ((T3_o_des - T4_o) / eta_t_des)
    gama_dash3 = Cp_dash3 / (Cp_dash3 - R_dash)
    P4_o = P3_o * (T4a_d / T3_o_des) ** (gama_dash3 / (gama_dash3 - 1.0))
    pai_t = P3_o / P4_o

    Cp_dash4 = cp_gas(T4_o)
    gama_dash4 = Cp_dash4 / (Cp_dash4 - R_dash)
    TPower = (m_fuel + m_dot_des) * (Cp_dash3 * T3_o_des - Cp_dash3 * T4_o)

    # Through the exit nozzle (convergent)
    T5_o = T4_o
    pi_n = P4_o / P_amb
    pi_n_cr = 1.0 / (
        1.0 - ((gama_dash4 - 1.0) / (eta_EN_des * (gama_dash4 + 1.0)))
    ) ** (gama_dash4 / (gama_dash4 - 1.0))

    if pi_n < pi_n_cr:
        choked = False
        P_5 = P_amb
        T_5 = T4_o - (
            T4_o
            * eta_EN_des
            * (1.0 - (P_amb / P4_o) ** ((gama_dash4 - 1.0) / gama_dash4))
        )
        C_5 = math.sqrt(2.0 * Cp_dash4 * (T4_o - T_5))
    else:
        choked = True
        T_5 = (2.0 / (gama_dash4 + 1.0)) * T4_o
        # NB: the original divides by pi_n (not pi_n_cr) here; kept as-is.
        P_5 = P4_o * (1.0 / pi_n)
        C_5 = math.sqrt(gama_dash4 * R_dash * T_5)

    V = M * math.sqrt(gama1 * R * T_amb)
    Thrust = m_dot_t * C_5 - m_dot_des * V
    SFC = (3600.0 * (Cp_dash3 * T3_o_des - Cp2 * T2_o)) / (eta_cc_des * LHV * C_5)

    return DesignPoint(
        T_o=T_o,
        P_o=P_o,
        P_amb=P_amb,
        T_amb=T_amb,
        P1_o=P1_o,
        T1_o=T1_o,
        P2_o=P2_o,
        T2_o=T2_o,
        P3_o=P3_o,
        T3_o=T3_o_des,
        P4_o=P4_o,
        T4_o=T4_o,
        T5_o=T5_o,
        P_5=P_5,
        T_5=T_5,
        m_fuel=m_fuel,
        m_dot_t=m_dot_t,
        pai_t=pai_t,
        C_5=C_5,
        CPower=CPower,
        TPower=TPower,
        Thrust=Thrust,
        SFC=SFC,
        Cp1=Cp1,
        Cp2=Cp2,
        Cp_dash3=Cp_dash3,
        Cp_dash4=Cp_dash4,
        gama1=gama1,
        gama_dash3=gama_dash3,
        gama_dash4=gama_dash4,
        nozzle_choked=choked,
    )
