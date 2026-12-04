"""The engine model f(x, u; h): one sampling period per call.

Usage
-----
One sampling period, with the instance owning the state::

    engine = SR30Engine()
    res = engine.step(0.0018)          # first call performs the steady-state solve
    res = engine.step(0.0021)          # subsequent calls advance one step

Functional form, with the state passed in and returned::

    res, N, beta_c, beta_t = physics_based_model_realtime(
        0.0018, 0, 0, 0.436, 0.77, 0.665, counter, N, beta_c, beta_t)

The functional form uses a module-level default engine that is built on the
first call; use :func:`reset_default_engine` to rebuild it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .atmosphere import standard_atmosphere
from .config import AmbientState, EngineConfig
from .design_point import DesignPoint, design_point_calculation
from .maps import ScaledMaps, build_scaled_maps
from .newton import (
    LOW_FUEL_THRESHOLD,
    X_GUESS_DEFAULT,
    X_GUESS_LOW_FUEL,
    newton_raphson_gf_demand,
    newton_raphson_gf_demand_tr,
)
from .results import Results

__all__ = [
    "SR30Engine",
    "DesignData",
    "build_design_data",
    "physics_based_model_realtime",
    "reset_default_engine",
]


@dataclass(frozen=True)
class DesignData:
    """Design data computed once and reused at every step."""

    design: DesignPoint
    maps: ScaledMaps
    ambient: AmbientState


def build_design_data(
    cfg: EngineConfig,
    *,
    H: float | None = None,
    M: float | None = None,
    eta_c_des: float | None = None,
    eta_t_des: float | None = None,
) -> DesignData:
    """Compute the design point and the scaled maps."""
    H = cfg.H if H is None else float(H)
    M = cfg.M if M is None else float(M)
    eta_c = cfg.eta_c_des if eta_c_des is None else float(eta_c_des)
    eta_t = cfg.eta_t_des if eta_t_des is None else float(eta_t_des)

    T_o, P_o, P_amb, T_amb = standard_atmosphere(M, H, cfg.gamma)

    design = design_point_calculation(
        cfg.m_dot_des,
        M,
        P_amb,
        T_amb,
        cfg.gamma_dash,
        cfg.gamma,
        cfg.R,
        cfg.R_dash,
        cfg.Cp_dash,
        cfg.Cp,
        cfg.pi_d_des,
        P_o,
        T_o,
        cfg.comp_ratio_des,
        eta_c,
        cfg.segma_cc_des,
        cfg.T3_o_des,
        cfg.LHV,
        cfg.eta_cc_des,
        eta_t,
        cfg.eta_EN_des,
        cfg.eta_mech,
    )

    maps = build_scaled_maps(
        m_dot_des=cfg.m_dot_des,
        eta_c_des=eta_c,
        comp_ratio_des=cfg.comp_ratio_des,
        T1_o_des=design.T1_o,
        P1_o_des=design.P1_o,
        m_dot_t_des=design.m_dot_t,
        eta_t_des=eta_t,
        pai_t_des=design.pai_t,
        T3_o_des=cfg.T3_o_des,
        P3_o_des=design.P3_o,
    )

    ambient = AmbientState(T_o=design.T_o, P_amb=design.P_amb, T_amb=design.T_amb)
    return DesignData(design=design, maps=maps, ambient=ambient)


class SR30Engine:
    """Single-spool SR-30 turbojet model.

    Parameters
    ----------
    config:
        Engine constants and component health.  Defaults to the values used by
        the validation against the experimental data (``eta_c = 0.665``, ``eta_t = 0.77``).
    """

    def __init__(self, config: EngineConfig | None = None):
        self.config = EngineConfig() if config is None else config
        self._design_data: DesignData | None = None

        # State.
        self.counter = 0
        self.N = 0.0
        self.beta_c = 0.0
        self.beta_t = 0.0

        self.last: Results | None = None
        self.last_amatrix: np.ndarray | None = None

    # ------------------------------------------------------------------ setup
    @property
    def design_data(self) -> DesignData:
        if self._design_data is None:
            self._design_data = build_design_data(self.config)
        return self._design_data

    @property
    def design(self) -> DesignPoint:
        return self.design_data.design

    @property
    def maps(self) -> ScaledMaps:
        return self.design_data.maps

    def _ensure_design(self, H=None, M=None, eta_c_des=None, eta_t_des=None) -> DesignData:
        """Build the design data once, honouring first-call overrides."""
        if self._design_data is None:
            self._design_data = build_design_data(
                self.config,
                H=H,
                M=M,
                eta_c_des=eta_c_des,
                eta_t_des=eta_t_des,
            )
        return self._design_data

    def reset(self) -> None:
        """Forget the state (but keep the design data)."""
        self.counter = 0
        self.N = 0.0
        self.beta_c = 0.0
        self.beta_t = 0.0
        self.last = None
        self.last_amatrix = None

    def reset_all(self) -> None:
        """Forget the state *and* the design data."""
        self._design_data = None
        self.reset()

    def initialize(self, gf: float, rpm: float) -> Results:
        """Start from the steady matching solution at a known shaft speed.

        The three-unknown solve is run first (it gives good starting values for
        the compressor and turbine betas), then the two-unknown matching problem
        is solved at ``rpm``.  The state is left ready for the next dynamic step:
        ``counter`` becomes 1 and ``N`` is exactly ``rpm``.
        """
        cfg = self.config
        data = self._ensure_design()
        gf = float(gf)
        x_guess = X_GUESS_LOW_FUEL if gf <= LOW_FUEL_THRESHOLD else X_GUESS_DEFAULT

        steady_am, _ = newton_raphson_gf_demand(cfg, data.maps, data.ambient, gf, x_guess)
        amatrix, results = newton_raphson_gf_demand_tr(
            cfg,
            data.maps,
            data.ambient,
            gf,
            float(rpm),
            [steady_am[0], steady_am[2]],
        )

        self.counter = 1
        self.N = float(rpm)
        self.beta_c = float(amatrix[0])
        self.beta_t = float(amatrix[1])
        self.last = results
        self.last_amatrix = amatrix
        return results

    # --------------------------------------------------------------- dynamics
    def _compute(
        self,
        gf: float,
        counter: int,
        rpm: float,
        beta_c: float,
        beta_t: float,
        delta_t: float,
        *,
        design_overrides: dict | None = None,
    ):
        cfg = self.config
        data = self._ensure_design(**(design_overrides or {}))
        maps = data.maps
        amb = data.ambient

        if counter == 0:
            # Steady-state initialisation.
            x_guess = X_GUESS_LOW_FUEL if gf <= LOW_FUEL_THRESHOLD else X_GUESS_DEFAULT
            steady_am, steady_res = newton_raphson_gf_demand(cfg, maps, amb, gf, x_guess)
            rpm = steady_res.N
            beta_c = steady_am[0]
            beta_t = steady_am[2]

        amatrix, results = newton_raphson_gf_demand_tr(
            cfg, maps, amb, gf, rpm, [beta_c, beta_t]
        )
        beta_c = amatrix[0]
        beta_t = amatrix[1]

        rpm_old = results.N
        rpm_new = rpm_old + (
            3600.0 * results.delta_power / (4.0 * rpm_old * cfg.J_polar * math.pi**2)
        ) * delta_t

        return results, rpm_new, beta_c, beta_t, amatrix

    def step(self, gf: float, delta_t: float | None = None) -> Results:
        """Advance the engine by one sampling period and return the outcome.

        The first call also performs the steady-state initialisation, matching
        the ``counter == 0`` branch of :meth:`step`.
        """
        dt = self.config.delta_t if delta_t is None else float(delta_t)
        results, n_new, beta_c, beta_t, amatrix = self._compute(
            float(gf), self.counter, self.N, self.beta_c, self.beta_t, dt
        )
        self.N = n_new
        self.beta_c = beta_c
        self.beta_t = beta_t
        self.last = results
        self.last_amatrix = amatrix
        self.counter += 1
        return results

    def step_raw(
        self,
        gf,
        H=0.0,
        M=0.0,
        delta_t=0.436,
        eta_t_des=0.77,
        eta_c_des=0.665,
        counter=0,
        RPM=0.0,
        BetaCompressor=0.0,
        BetaTurbine=0.0,
    ):
        """Functional form; the state is passed in and returned."""
        results, n_new, beta_c, beta_t, amatrix = self._compute(
            float(gf),
            int(counter),
            float(RPM),
            float(BetaCompressor),
            float(BetaTurbine),
            float(delta_t),
            design_overrides={
                "H": H,
                "M": M,
                "eta_c_des": eta_c_des,
                "eta_t_des": eta_t_des,
            },
        )
        self.last = results
        self.last_amatrix = amatrix
        return results, n_new, beta_c, beta_t

    # ------------------------------------------------------------------ extras
    def simulate(self, fuel_flow, delta_t=None, dt=None):
        """Open-loop simulation helper; see :mod:`sr30.experiment`."""
        from .experiment import simulate_open_loop

        return simulate_open_loop(
            self, fuel_flow, self.config.delta_t if delta_t is None else delta_t, dt=dt
        )

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"SR30Engine(eta_c={self.config.eta_c_des:g}, "
            f"eta_t={self.config.eta_t_des:g}, N={self.N:.0f} rpm)"
        )


# --------------------------------------------------------------------------
# Module-level functional form (shared default engine)
# --------------------------------------------------------------------------
_DEFAULT_ENGINE: SR30Engine | None = None


def reset_default_engine() -> None:
    """Emulate ``clear Physics_based_model_realtime`` (drops the persistent DATA)."""
    global _DEFAULT_ENGINE
    _DEFAULT_ENGINE = None


def physics_based_model_realtime(
    Gf_tr1,
    H=0.0,
    M=0.0,
    delta_t=0.436,
    eta_t_des=0.77,
    eta_c_des=0.665,
    counter=0,
    RPM=0.0,
    BetaCompressor=0.0,
    BetaTurbine=0.0,
):
    """One step of the default engine; returns ``(results, N, beta_c, beta_t)``."""
    global _DEFAULT_ENGINE
    if _DEFAULT_ENGINE is None:
        _DEFAULT_ENGINE = SR30Engine()
    return _DEFAULT_ENGINE.step_raw(
        Gf_tr1,
        H=H,
        M=M,
        delta_t=delta_t,
        eta_t_des=eta_t_des,
        eta_c_des=eta_c_des,
        counter=counter,
        RPM=RPM,
        BetaCompressor=BetaCompressor,
        BetaTurbine=BetaTurbine,
    )
