"""High-fidelity plant: the SR-30 component-level model f(x, u; h).

Thin stateless wrapper around :class:`sr30.SR30Engine` (``physics_model/``):
one call advances the engine by one sampling period from a given state, fuel
flow and health ``h = (eta_C, eta_T)``.

State ``x = [N, beta_C, beta_T]``; the extra output is ``T3_o = R(9)``.
"""

from __future__ import annotations

from collections import OrderedDict

import numpy as np

from . import _paths  # noqa: F401  (puts sr30 on sys.path)
from .config import Health
from sr30 import EngineConfig, SR30Engine  # type: ignore  # noqa: E402

__all__ = ["PhysicsPlant", "PlantDiverged"]


class PlantDiverged(RuntimeError):
    """The matching iteration produced a non-finite operating point."""


class PhysicsPlant:
    """Physics-based SR-30 engine evaluated at a (possibly time-varying) health.

    Engines (design point + scaled maps) are cached per health value, quantised
    to ``health_quantum`` so that slow health ramps reuse the cache.
    """

    def __init__(self, health: Health, Ts: float = 0.436, *, health_quantum: float = 1e-4,
                 cache_size: int = 64):
        self.health = health
        self.Ts = float(Ts)
        self.q = float(health_quantum)
        self._cache: OrderedDict[tuple, SR30Engine] = OrderedDict()
        self._cache_size = cache_size

    # ------------------------------------------------------------------ engines
    def _key(self, h: Health) -> tuple:
        return (round(h.eta_c / self.q), round(h.eta_t / self.q))

    def engine(self, h: Health | None = None) -> SR30Engine:
        h = self.health if h is None else h
        key = self._key(h)
        eng = self._cache.get(key)
        if eng is None:
            eta_c, eta_t = key[0] * self.q, key[1] * self.q
            eng = SR30Engine(EngineConfig().with_health(eta_c=eta_c, eta_t=eta_t))
            _ = eng.design_data
            self._cache[key] = eng
            if len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)
        else:
            self._cache.move_to_end(key)
        return eng

    # ----------------------------------------------------------------- dynamics
    def initial_state(self, u: float, h: Health | None = None):
        """``silentPhysics(u, 0, Ts, eta_t, eta_c, 0, 0, 0)``: steady solve + one step."""
        eng = self.engine(h)
        eng.reset()
        res = eng.step(float(u), self.Ts)
        x = np.array([eng.N, eng.beta_c, eng.beta_t], dtype=float)
        if not np.all(np.isfinite(x)):
            raise PlantDiverged(f"initialisation failed at u={u}")
        return x, float(res.T3_o)

    def step(self, x, u: float, k: int = 1, h: Health | None = None, *, check: bool = True):
        """One sampling period from state ``x`` with fuel ``u``.

        Returns ``(x_next, T3_o)``.  ``k`` is the step counter; only ``k == 0``
        changes behaviour (steady-state initialisation), so it is clamped to 1.
        """
        eng = self.engine(h)
        eng.counter = max(int(k), 1)
        eng.N, eng.beta_c, eng.beta_t = float(x[0]), float(x[1]), float(x[2])
        res = eng.step(float(u), self.Ts)
        xn = np.array([eng.N, eng.beta_c, eng.beta_t], dtype=float)
        t3 = float(res.T3_o)
        if check and not (np.all(np.isfinite(xn)) and np.isfinite(t3)):
            raise PlantDiverged(f"plant diverged at x={x}, u={u}")
        return xn, t3

    def rollout(self, x, U, k: int = 1, h: Health | None = None, *, check: bool = False):
        """Open-loop prediction over a sequence ``U`` (used by physics-based MPC).

        Returns arrays ``X`` (len(U) x 3) and ``T3`` (len(U)).
        """
        X = np.empty((len(U), 3))
        T3 = np.empty(len(U))
        xx = np.asarray(x, dtype=float)
        for j, u in enumerate(U):
            xx, t3 = self.step(xx, u, k + j, h, check=check)
            X[j] = xx
            T3[j] = t3
        return X, T3


# ------------------------------------------------------------------ idle line
def _sustains(plant: PhysicsPlant, h: Health, u: float, u_hi: float, n_hi: int = 40,
              n_lo: int = 80) -> bool:
    """Engine starts at ``u``, survives an acceleration to ``u_hi`` and a cut back to ``u``."""
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            x, _ = plant.initial_state(u, h)
            for k, uu in enumerate(np.r_[np.full(n_hi, u_hi), np.full(n_lo, u)]):
                x, _ = plant.step(x, uu, k + 1, h)
            return True
        except (PlantDiverged, ValueError, FloatingPointError):
            return False


def idle_fuel(h: Health, *, Ts: float = 0.436, u_lo: float = 0.0017, u_hi: float = 0.0037,
              tol: float = 1e-6) -> float:
    """Smallest fuel flow the plant sustains at health ``h`` (bisection)."""
    # The steady-state (3-unknown) initial solve also fails at *high* fuel on a
    # heavily degraded engine, while the transient from idle does not; so the
    # bracket comes from a coarse upward scan rather than from u_hi.
    plant = PhysicsPlant(h, Ts)
    if _sustains(plant, h, u_lo, u_hi):
        return u_lo
    lo, hi = u_lo, None
    for u in np.arange(u_lo + 1e-4, u_hi + 1e-12, 1e-4):
        if _sustains(plant, h, float(u), u_hi):
            hi = float(u)
            break
        lo = float(u)
    if hi is None:
        raise PlantDiverged(f"no sustainable fuel flow at {h}")
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if _sustains(plant, h, mid, u_hi):
            hi = mid
        else:
            lo = mid
    return hi


def idle_table(h0: Health, h_max: Health, *, levels=None, margin: float = 0.03, Ts: float = 0.436,
               u_min: float = 0.0017, u_max: float = 0.0037):
    """Idle schedule ((level, u_min), ...) along h0 -> h_max, with a relative margin.

    Monotone by construction (running maximum), so u_min never decreases with
    degradation.
    """
    levels = np.linspace(0, 1, 11) if levels is None else np.asarray(levels)
    out, run = [], u_min
    for g in levels:
        u = idle_fuel(h0.lerp(h_max, float(g)), Ts=Ts, u_lo=u_min, u_hi=u_max)
        u = u_min if u <= u_min else min(u * (1 + margin), u_max)
        run = max(run, u)
        out.append((float(g), float(run)))
    return tuple(out)
