"""Engine constants and configuration.

All constants live in a dataclass and the component health is given by
``eta_c_des`` / ``eta_t_des``, so a whole health sweep is just a list of
``replace(config, eta_c_des=..., ...)``.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

__all__ = ["EngineConfig", "AmbientState"]


@dataclass(frozen=True)
class EngineConfig:
    """Constants of the SR-30 model."""

    # --- gas properties -----------------------------------------------------
    Cp: float = 1005.0
    gamma: float = 1.4
    Cp_dash: float = 1145.0
    R: float = 287.1
    gamma_dash: float = 1.33
    R_dash: float = 288.5

    # --- design point -------------------------------------------------------
    m_dot_des: float = 0.27
    N_des: float = 82000.0
    comp_ratio_des: float = 3.2
    T3_o_des: float = 985.0
    eta_in_des: float = 1.0
    eta_cc_des: float = 0.98
    segma_cc_des: float = 0.99
    eta_EN_des: float = 0.98
    pi_d_des: float = 1.0
    LHV: float = 43.28e6

    # --- health (component isentropic efficiencies) -------------------------
    #: 0.665 / 0.77 are the values the validation driver actually uses.
    eta_c_des: float = 0.665
    eta_t_des: float = 0.77

    # --- mechanics ----------------------------------------------------------
    eta_mech: float = 0.98
    J_polar: float = 6e-4
    An: float = 0.0025

    # --- operating condition ------------------------------------------------
    H: float = 0.0
    M: float = 0.0

    # --- default sampling period -------------------------------------------
    #: The validation driver uses 0.436 s (its ``Ts = 0.1`` comment is stale).
    delta_t: float = 0.436

    def with_health(self, eta_c: float, eta_t: float) -> "EngineConfig":
        """Return a copy of this configuration with new component health."""
        return replace(self, eta_c_des=float(eta_c), eta_t_des=float(eta_t))


@dataclass(frozen=True)
class AmbientState:
    """Design-point quantities computed once and reused at every step."""

    T_o: float
    P_amb: float
    T_amb: float
