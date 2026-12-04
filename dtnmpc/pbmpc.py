"""Physics-based nonlinear MPC (PB-MPC), Section 5.2.

* SQP (``scipy.optimize.minimize(method="SLSQP")``), at most ``pb_maxiter``
  iterations and ``pb_maxfev`` objective evaluations (finite-difference points
  included);
* the cost of the MPC problem, nonlinear output constraints (T03 <= T_limit,
  N_min <= N <= N_max at every prediction step), linear rate constraints and
  bounds;
* forward-difference gradients evaluated in parallel worker processes, each
  worker owning its own physics engine;
* shifted warm start ``[W(2:end); W(end)]``.
"""

from __future__ import annotations

import concurrent.futures as cf
import multiprocessing as mp

import numpy as np
from scipy.optimize import minimize

from .config import Health, Settings
from .plant import PhysicsPlant

__all__ = ["PhysicsMPC"]

_W_PLANT: PhysicsPlant | None = None


def _winit(health, Ts):
    global _W_PLANT
    _W_PLANT = PhysicsPlant(Health(*health), Ts)


def _wrollout(args):
    x, U, k = args
    try:
        X, T3 = _W_PLANT.rollout(x, U, k)
    except Exception:  # noqa: BLE001
        X, T3 = np.full((len(U), 3), np.nan), np.full(len(U), np.nan)
    return X, T3


class _Budget(Exception):
    pass


class PhysicsMPC:
    def __init__(self, settings: Settings, health: Health, *, workers: int | None = None,
                 fd_step: float = 1.5e-8):
        self.s = settings
        self.health = health
        self.plant = PhysicsPlant(health, settings.Ts)
        self.workers = settings.pb_workers if workers is None else workers
        self.fd_step = fd_step
        self.pool = None
        if self.workers and self.workers > 1:
            self.pool = cf.ProcessPoolExecutor(
                max_workers=self.workers, mp_context=mp.get_context("spawn"),
                initializer=_winit, initargs=(health.as_tuple(), settings.Ts))
        self.W = None
        self.n_infeasible = 0
        self.last_info = {}
        self.t3_limit = settings.T3_pb_limit      # exact model: no margin

    def close(self):
        if self.pool is not None:
            self.pool.shutdown(cancel_futures=True)
            self.pool = None

    def reset(self, u0: float):
        self.W = np.full(self.s.Np, float(u0))

    # ----------------------------------------------------------- evaluation
    def _jc(self, X, T3, U, up, ref):
        s = self.s
        if not (np.all(np.isfinite(X)) and np.all(np.isfinite(T3))):
            return 1e30, -np.ones(3 * len(U)) * 1e6
        prev = np.concatenate([[up], U[:-1]])
        J = float(np.sum((X[:, 0] - ref) ** 2 + U ** 2 + 1e4 * (U - prev) ** 2))
        # SLSQP convention: c >= 0
        c = np.empty(3 * len(U))
        c[0::3] = np.minimum(self.t3_limit - T3, 1e6)
        c[1::3] = X[:, 0] - s.N_min
        c[2::3] = s.N_max - X[:, 0]
        return J, c

    def _rollouts(self, x, Us, k):
        if self.pool is None or len(Us) == 1:
            out = []
            for U in Us:
                try:
                    out.append(self.plant.rollout(x, U, k))
                except Exception:  # noqa: BLE001
                    out.append((np.full((len(U), 3), np.nan), np.full(len(U), np.nan)))
            return out
        return list(self.pool.map(_wrollout, [(x, U, k) for U in Us]))

    # ---------------------------------------------------------------- solve
    def __call__(self, x, ref, u_prev, k: int = 1, u_min: float | None = None) -> float:
        s = self.s
        ulo = s.u_min if u_min is None else float(u_min)
        x = np.asarray(x, float)
        ref = np.asarray(ref, float)[: s.Np]
        if self.W is None:
            self.reset(u_prev)
        z0 = np.concatenate([self.W[1:], self.W[-1:]])
        z0 = np.clip(z0, ulo, s.u_max)
        cache: dict = {}
        nfev = [0]
        best = [None, np.inf]

        def evaluate(zs):
            todo = [z for z in zs if z.tobytes() not in cache]
            if todo:
                if nfev[0] + len(todo) > s.pb_maxfev:
                    raise _Budget
                nfev[0] += len(todo)
                for z, (X, T3) in zip(todo, self._rollouts(x, todo, k)):
                    J, c = self._jc(X, T3, z, u_prev, ref)
                    cache[z.tobytes()] = (J, c)
                    lin = np.all(np.abs(np.diff(np.concatenate([[u_prev], z]))) <= s.du_max + 1e-12)
                    if lin and np.all(c >= -1e-5) and J < best[1]:
                        best[0], best[1] = z.copy(), J
            return [cache[z.tobytes()] for z in zs]

        def grads(z):
            h = self.fd_step * np.maximum(1.0, np.abs(z))
            pts = [z] + [z + h[i] * np.eye(len(z))[i] for i in range(len(z))]
            vals = evaluate(pts)
            J0, c0 = vals[0]
            gJ = np.array([(vals[i + 1][0] - J0) / h[i] for i in range(len(z))])
            gc = np.stack([(vals[i + 1][1] - c0) / h[i] for i in range(len(z))], axis=1)
            return gJ, gc

        # SLSQP is run on the scaled problem v = (z - u_min) / span, J / J0 and
        # per-constraint scales; the optimum is unchanged, but without scaling the
        # QP subproblem is ill-conditioned (J ~ 1e9, dJ/dz ~ 1e15) and fails.
        Np = s.Np
        span = s.u_max - s.u_min
        to_z = lambda v: s.u_min + span * np.asarray(v, float)  # noqa: E731
        v0 = (z0 - s.u_min) / span
        J0 = max(evaluate([z0])[0][0], 1.0) if np.isfinite(evaluate([z0])[0][0]) else 1e10
        cs = np.tile([1e-2, 1e-4, 1e-4], Np)
        D = np.eye(Np) - np.diag(np.ones(Np - 1), -1)
        d = np.zeros(Np); d[0] = (u_prev - s.u_min) / span
        dv = s.du_max / span
        cons = [
            {"type": "ineq", "fun": lambda v: dv - (D @ v - d), "jac": lambda v: -D},
            {"type": "ineq", "fun": lambda v: dv + (D @ v - d), "jac": lambda v: D},
            {"type": "ineq", "fun": lambda v: cs * evaluate([to_z(v)])[0][1],
             "jac": lambda v: cs[:, None] * grads(to_z(v))[1] * span},
        ]
        status = "ok"
        try:
            res = minimize(lambda v: evaluate([to_z(v)])[0][0] / J0, v0,
                           jac=lambda v: grads(to_z(v))[0] * span / J0,
                           method="SLSQP", bounds=[((ulo - s.u_min) / span, 1.0)] * Np, constraints=cons,
                           options={"maxiter": s.pb_maxiter, "ftol": 1e-10})
            z = to_z(res.x)
            status = res.message
        except _Budget:
            z = None
            status = "maxfev"
        # return the best feasible point seen,
        # falling back to the (projected) warm start.
        if z is None or z.tobytes() not in cache or not (np.all(cache[z.tobytes()][1] >= -1e-5)):
            z = best[0] if best[0] is not None else z0
        z = np.clip(z, ulo, s.u_max)
        z[0] = np.clip(z[0], u_prev - s.du_max, u_prev + s.du_max)
        feasible = best[0] is not None
        if not feasible:
            self.n_infeasible += 1
        self.W = z
        self.last_info = {"nfev": nfev[0], "status": str(status), "feasible": feasible}
        return float(z[0])
