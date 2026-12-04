"""Experiment settings.

The defaults are the values used for every result reported in the paper
(Section 5: Ts = 0.436 s, Np = Nc = 5, Wf in [u_min(h), 0.0037] kg/s,
|dWf| <= 1e-4 kg/s, T03 <= 1100 K with a 100 K margin for the data-driven
model, 9-20-20-1 controller trained with DAgger, calibrated adaptation rules).
The idle line ``u_min(h)`` and the calibrated thresholds are read from the model
folder by ``scripts/_common.py::settings_from``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace

__all__ = ["Health", "CEMSettings", "AdaptationSettings", "Settings", "H0", "HD", "HMAX",
           "degradation_level"]


@dataclass(frozen=True)
class Health:
    """Component health h = [eta_C, eta_T]."""

    eta_c: float
    eta_t: float

    def lerp(self, other: "Health", g: float) -> "Health":
        g = float(min(max(g, 0.0), 1.0))
        return Health(self.eta_c + g * (other.eta_c - self.eta_c),
                      self.eta_t + g * (other.eta_t - self.eta_t))

    def as_tuple(self):
        return (self.eta_c, self.eta_t)


H0 = Health(0.68, 0.81)     # nominal
HD = Health(0.65, 0.79)     # h_1 in the paper: degraded condition of the main comparison
HMAX = Health(0.61, 0.75)   # h_max: end of the degradation span


def degradation_level(h: Health, h0: Health = H0, h_max: Health = HMAX) -> float:
    """Projection of h on the segment h0 -> h_max (0 = nominal, 1 = h_max)."""
    a = (h0.eta_c - h.eta_c) * (h0.eta_c - h_max.eta_c) + (h0.eta_t - h.eta_t) * (h0.eta_t - h_max.eta_t)
    b = (h0.eta_c - h_max.eta_c) ** 2 + (h0.eta_t - h_max.eta_t) ** 2
    return float(min(max(a / b, 0.0), 1.0))


@dataclass(frozen=True)
class CEMSettings:
    population: int = 16384
    iterations: int = 3
    elite_frac: float = 0.05
    smoothing: float = 0.70
    sigma0: float = 5e-4
    sigma_min: float = 1e-5
    #: what to do if no candidate sequence is feasible: "hold" keeps the previous
    #: input, "raise" raises NoFeasibleSequence
    on_infeasible: str = "hold"


@dataclass(frozen=True)
class AdaptationSettings:
    #: "revised" = proposed rules (alpha bands + eps_k check, Section 4.2);
    #: "paper"   = buffer-triggered baseline (adapt every n_trig samples)
    policy: str = "revised"
    # --- buffer-triggered baseline -------------------------------------------
    n_trig: int = 1000
    n_d: int = 1000                 # MPC-labelled samples per refinement cycle
    val_eps: float = 0.05           # validation threshold (normalised MSE of pi+)
    # --- proposed rules (defaults; replaced by the calibrated thresholds) -----
    alpha_keep: float = 4.0         # [%]
    alpha_refine_now: float = 16.0
    alpha_suspend: float = 32.0
    check_every: int = 400          # K
    eps_pct: float = 10.0           # controller threshold epsilon [%]
    filter_rho: float = 0.995
    filter_dist: float = 0.05
    filter_window: int = 20
    delta: float = 2.22e-16
    #: outputs used for alpha: (0, 3) = measurable N and T03
    alpha_outputs: tuple = (0, 3)
    #: calibrated thresholds (scripts/run_calibrate.py); overrides alpha_* / eps_pct
    thresholds_file: str = ""
    #: Rule 2 training data: perturbed-reference conditions labelled per check
    #: and a replay memory of recent labels (0 / 0 = only the labels since the
    #: last replacement, the "from scratch" ablation of the paper)
    aug_per_check: int = 400
    replay_size: int = 4000
    #: "adapt" or "observe" (compute alpha / eps_k only; commissioning calibration)
    mode: str = "adapt"
    # --- fine-tuning ---------------------------------------------------------
    engine_epochs: int = 200
    controller_epochs: int = 200
    controller_max_fail: int = 20
    #: DAgger in Rule 2: after a replacement is fine-tuned, it is rolled out on the
    #: current engine model from logged states, the visited states are labelled by
    #: CEM and added to the replay memory, and the controller is fine-tuned again.
    dagger_rounds: int = 1
    dagger_rollouts: int = 16
    dagger_steps: int = 50


@dataclass(frozen=True)
class Settings:
    Ts: float = 0.436
    Np: int = 5
    u_min: float = 0.0017
    u_max: float = 0.0037
    du_max: float = 1e-4
    N_min: float = 40000.0
    N_max: float = 80000.0
    T3_max: float = 1100.0
    T3_margin: float = 100.0
    #: TIT constraint in every MPC: T03 <= T3_max for the physics-based model
    #: (PB-MPC) and T03 <= T3_max - T3_margin for the data-driven model (CEM
    #: targets, labels, DD-MPC); the margin covers the T03 prediction error of f-hat.
    T3_constraint: bool = True
    w_track: float = 1.0
    w_u: float = 1.0
    w_du: float = 1e4
    h0: Health = H0
    hd: Health = HD
    h_max: Health = HMAX
    #: idle (minimum-flow stop) schedule: ((level, u_min), ...) along h0 -> h_max,
    #: see plant.idle_table(); empty = constant u_min
    idle_table: tuple = ()
    # reference generator: 6 segments of 50-100 samples, values in [45k, 80k] rpm
    ref_lo: int = 45000
    ref_span: int = 35000
    test_seed: int = 4
    test_seeds: tuple = (4, 11, 12, 13, 14)
    episode_segments: int = 6
    episode_length: int = 1000      # offline training episodes (Algorithm 2)
    # data sizes
    n_engine_samples: int = 1000
    n_episodes: int = 10
    engine_hidden: int = 6
    controller_hidden: int = 20
    controller_hidden2: int = 20     # second hidden layer (0 = single hidden layer)
    offline_dagger_rounds: int = 2   # DAgger rounds after Algorithm 2
    cem: CEMSettings = field(default_factory=CEMSettings)
    adapt: AdaptationSettings = field(default_factory=AdaptationSettings)
    # physics-based MPC (SLSQP, 10 iterations / 30 function evaluations)
    pb_maxiter: int = 10
    pb_maxfev: int = 30
    pb_workers: int = 10

    @property
    def T3_limit(self) -> float:
        return self.T3_max - self.T3_margin

    @property
    def T3_mpc_limit(self) -> float:
        """Limit used with the data-driven prediction model f-hat (T3_max - margin)."""
        return self.T3_limit if self.T3_constraint else float("inf")

    @property
    def T3_pb_limit(self) -> float:
        """Limit used with the physics-based prediction model (no margin)."""
        return self.T3_max if self.T3_constraint else float("inf")

    def u_min_at(self, h: Health | None) -> float:
        """Minimum fuel flow (idle line) for plant health ``h``."""
        if h is None or not self.idle_table:
            return self.u_min
        g = degradation_level(h, self.h0, self.h_max)
        lv = [p[0] for p in self.idle_table]
        um = [p[1] for p in self.idle_table]
        import numpy as np

        return float(max(self.u_min, np.interp(g, lv, um)))

    @property
    def n_ctrl_inputs(self) -> int:
        return 1 + 3 + self.Np

    def with_(self, **kw) -> "Settings":
        return replace(self, **kw)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Settings":
        d = dict(d)
        d["h0"] = Health(**d["h0"])
        d["hd"] = Health(**d["hd"])
        d["h_max"] = Health(**d["h_max"])
        d["idle_table"] = tuple(tuple(p) for p in d.get("idle_table", ()))
        d["test_seeds"] = tuple(d.get("test_seeds", ()))
        d["adapt"] = dict(d["adapt"])
        d["adapt"]["alpha_outputs"] = tuple(d["adapt"].get("alpha_outputs", (0, 3)))
        d["cem"] = CEMSettings(**d["cem"])
        d["adapt"] = AdaptationSettings(**d["adapt"])
        return cls(**d)
