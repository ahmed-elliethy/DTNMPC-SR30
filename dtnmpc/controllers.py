"""Controllers behind one interface, and the closed-loop evaluation (Section 5.2).

``act(k, x, u_prev, ref_seg) -> u`` for

* :class:`NNController`  -- NN-MPC-*: forward pass of the surrogate pi
* :class:`CEMController` -- DD-MPC-*: online CEM-MPC on a data-driven model
* :class:`PBController`  -- PB-MPC-*: SQP MPC on the physics model
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .cem import CEMSolver, TorchEngine
from .config import Health, Settings
from .nets import FFNN, numpy_forward
from .plant import PhysicsPlant, PlantDiverged

__all__ = ["NNController", "CEMController", "PBController", "ClosedLoopResult", "run_closed_loop",
           "limit_action"]


def limit_action(u, u_prev, s: Settings, u_min: float | None = None):
    """Saturation and rate limit applied to the surrogate output (output limiter).

    ``u_min`` is the idle line at the current plant condition (default ``s.u_min``).
    """
    u = min(max(u, s.u_min if u_min is None else u_min), s.u_max)
    return min(max(u, u_prev - s.du_max), u_prev + s.du_max)


class NNController:
    name = "NN"

    def __init__(self, net: FFNN, settings: Settings, *, limiter: bool = True):
        self.s = settings
        self.limiter = limiter
        self.set_net(net)

    def set_net(self, net: FFNN):
        self.net = net
        self.p = net.numpy_params()

    def reset(self, u0):
        pass

    def act(self, k, x, u_prev, ref_seg, u_min=None):
        z = np.empty(self.p["in_lo"].shape[0])
        z[0] = u_prev
        z[1:4] = x
        z[4:] = ref_seg
        u = float(numpy_forward(self.p, z)[0])
        return limit_action(u, u_prev, self.s, u_min) if self.limiter else u


class CEMController:
    name = "DD-MPC"

    def __init__(self, engine: FFNN | TorchEngine, settings: Settings, *, solver: CEMSolver | None = None):
        self.s = settings
        self.solver = CEMSolver(settings) if solver is None else solver
        self.model = engine if isinstance(engine, TorchEngine) else TorchEngine(engine, self.solver.device)
        self.warm = None

    def reset(self, u0):
        self.warm = np.full((1, self.s.Np), float(u0))

    def act(self, k, x, u_prev, ref_seg, u_min=None):
        if self.warm is None:
            self.reset(u_prev)
        Ub, _ = self.solver.solve(np.asarray(x)[None], np.asarray(ref_seg)[None], [u_prev],
                                  self.warm, self.model, u_min=u_min)
        self.warm = CEMSolver.shift_warm(Ub)
        return float(Ub[0, 0])


class PBController:
    name = "PB-MPC"

    def __init__(self, mpc):
        self.mpc = mpc

    def reset(self, u0):
        self.mpc.reset(u0)

    def act(self, k, x, u_prev, ref_seg, u_min=None):
        return self.mpc(x, ref_seg, u_prev, k, u_min=u_min)


@dataclass
class ClosedLoopResult:
    name: str
    X: np.ndarray            # (n+1, 3)
    U: np.ndarray            # (n+1,)
    T3: np.ndarray           # (n,)
    ref: np.ndarray          # (n,)  reference aligned with X[1:]
    action_time: np.ndarray  # (n,)
    extra: dict = field(default_factory=dict)

    @property
    def n(self):
        return len(self.T3)

    @property
    def rpm_error(self):
        return np.abs(self.X[1:, 0] - self.ref)

    @property
    def flameout_step(self):
        return self.extra.get("flameout_step")

    def summary(self) -> dict:
        if self.n == 0:
            nan = float("nan")
            return {"method": self.name, "steps": 0, "flameout": True, "flameout_step": 0,
                    "mean_action_time_s": nan, "p99_action_time_s": nan, "mean_rpm_error": nan,
                    "max_T3_K": nan, "min_u": nan, "max_u": nan, "max_du": nan, "min_N": nan,
                    "max_N": nan}
        du = np.abs(np.diff(self.U))
        return {
            "method": self.name,
            "steps": self.n,
            "flameout": self.flameout_step is not None,
            "flameout_step": self.flameout_step,
            "mean_action_time_s": float(np.mean(self.action_time)),
            "p99_action_time_s": float(np.percentile(self.action_time, 99)),
            "mean_rpm_error": float(np.mean(self.rpm_error)),
            "max_T3_K": float(np.nanmax(self.T3)),
            "min_u": float(self.U[1:].min()), "max_u": float(self.U[1:].max()),
            "max_du": float(du.max()),
            "min_N": float(self.X[1:, 0].min()), "max_N": float(self.X[1:, 0].max()),
        }

    def save(self, path):
        np.savez(path, name=self.name, X=self.X, U=self.U, T3=self.T3, ref=self.ref,
                 action_time=self.action_time,
                 flameout_step=-1 if self.flameout_step is None else self.flameout_step,
                 infeasible_steps=int(self.extra.get("infeasible_steps", -1)))


def run_closed_loop(name, controller, settings: Settings, plant_health: Health, ref: np.ndarray,
                    *, n_steps: int | None = None, x0=None, verbose_every: int = 0,
                    health_fn=None) -> ClosedLoopResult:
    """Closed loop on the physics plant: the same degraded plant for every method.

    ``ref`` is the full reference (incl. the 20-sample prefix); the loop runs
    ``len(ref) - Np - 1`` steps unless ``n_steps`` is given.  ``health_fn(k)``
    optionally overrides the plant health per step.
    """
    s = settings
    plant = PhysicsPlant(plant_health, s.Ts)
    hfn = (lambda k: plant_health) if health_fn is None else health_fn
    u0 = s.u_min_at(hfn(0))
    if x0 is None:
        x0, _ = plant.initial_state(u0, hfn(0))
    n = len(ref) - s.Np - 1 if n_steps is None else min(n_steps, len(ref) - s.Np - 1)
    X = np.zeros((n + 1, 3)); X[0] = x0
    U = np.zeros(n + 1); U[0] = u0
    T3 = np.zeros(n); tt = np.zeros(n)
    controller.reset(u0)
    flameout = None
    t_start = time.perf_counter()
    for k in range(n):
        h = hfn(k)
        ulo = s.u_min_at(h)
        q = time.perf_counter()
        u = controller.act(k + 1, X[k], U[k], ref[k:k + s.Np], u_min=ulo)
        tt[k] = time.perf_counter() - q
        u = max(u, ulo)                       # actuator minimum-flow stop
        U[k + 1] = u
        try:
            X[k + 1], T3[k] = plant.step(X[k], u, k + 1, h)
        except PlantDiverged:
            flameout = k
            break
        if verbose_every and (k + 1) % verbose_every == 0:
            err = np.mean(np.abs(X[1:k + 2, 0] - ref[:k + 1]))
            print(f"  [{name}] {k + 1}/{n}  mean err {err:.0f} rpm  mean t {tt[:k + 1].mean():.4f} s"
                  f"  ({time.perf_counter() - t_start:.0f} s)", flush=True)
    m = n if flameout is None else flameout
    res = ClosedLoopResult(name, X[:m + 1], U[:m + 1], T3[:m], ref[:m].astype(float), tt[:m])
    if flameout is not None:
        res.extra["flameout_step"] = int(flameout)
        print(f"  [{name}] FLAME-OUT (plant diverged) at step {flameout}", flush=True)
    return res
