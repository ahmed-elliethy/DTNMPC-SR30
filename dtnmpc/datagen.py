"""Offline data generation: Algorithm 1 (engine data) and Algorithm 2 (MPC targets).

Algorithm 1: a fuel random walk
(+-1e-4 per step, clamped to the admissible range) excites the physics model at
health ``h`` and the tuples ``[u, N, bC, bT] -> [N+, bC+, bT+, T03]`` are logged.

Algorithm 2: closed-loop CEM-MPC on the
physics plant, with the data-driven model as the MPC prediction model, over
``n_episodes`` random reference episodes optimised as one batch.  Each step
logs ``[u-, x, r_k..r_{k+Np-1}] -> u*``.

:func:`label_conditions` is the model-only variant used by the side thread
(Algorithm 3, lines 9-12): sampled conditions are labelled by CEM against the
refined model, with no plant involved.
"""

from __future__ import annotations

import time

import numpy as np
import torch

from .cem import CEMSolver, TorchEngine
from .config import Health, Settings
from .nets import FFNN
from .plant import PhysicsPlant
from .reference import episode_reference

__all__ = ["engine_dataset", "controller_dataset", "label_conditions", "sample_conditions"]


def engine_dataset(settings: Settings, health: Health, n: int | None = None, seed: int = 4,
                   step: float | None = None):
    s = settings
    n = s.n_engine_samples if n is None else n
    step = s.du_max if step is None else step
    rs = np.random.RandomState(seed)
    plant = PhysicsPlant(health, s.Ts)
    u = s.u_min
    x, _ = plant.initial_state(u)
    X = np.zeros((n, 4)); Y = np.zeros((n, 4))
    for k in range(n):
        u = min(max(u + (2 * rs.rand() - 1) * step, s.u_min), s.u_max)
        z = np.r_[u, x]
        x, t3 = plant.step(x, u, k + 1)
        X[k] = z
        Y[k] = np.r_[x, t3]
    return X, Y


def controller_dataset(settings: Settings, engine: FFNN, health: Health, *,
                       n_episodes: int | None = None, solver: CEMSolver | None = None,
                       gpu_chunk: int = 25, verbose: bool = True):
    """Closed-loop CEM data generation. Returns dict with inputs, targets, T3, timing."""
    s = settings
    E = s.n_episodes if n_episodes is None else n_episodes
    solver = CEMSolver(s) if solver is None else solver
    model = TorchEngine(engine, solver.device)
    plant = PhysicsPlant(health, s.Ts)
    x0, _ = plant.initial_state(s.u_min)
    refs = [episode_reference(e + 1, x0[0], s) for e in range(E)]
    n_sim = np.array([len(r) - s.Np - 1 for r in refs])
    T = int(n_sim.max())
    X = np.zeros((E, T + 1, 3)); X[:, 0] = x0
    U = np.zeros((E, T + 1)); U[:, 0] = s.u_min
    warm = np.full((E, s.Np), s.u_min)
    T3 = np.full((E, T), np.nan)
    ins, outs = [], []
    gpu_t = np.zeros(T)
    t_all = time.perf_counter()
    for k in range(T):
        act = np.flatnonzero(k < n_sim)
        if act.size == 0:
            break
        for c0 in range(0, act.size, gpu_chunk):
            idx = act[c0:c0 + gpu_chunk]
            st = X[idx, k]
            rf = np.stack([refs[e][k:k + s.Np] for e in idx])
            up = U[idx, k]
            tg = time.perf_counter()
            Ub, _ = solver.solve(st, rf, up, warm[idx], model)
            gpu_t[k] += time.perf_counter() - tg
            warm[idx] = CEMSolver.shift_warm(Ub)
            for j, e in enumerate(idx):
                ins.append(np.r_[up[j], st[j], rf[j]])
                outs.append(Ub[j, 0])
                U[e, k + 1] = Ub[j, 0]
                X[e, k + 1], T3[e, k] = plant.step(X[e, k], Ub[j, 0], k + 1)
        if verbose and (k + 1) % 100 == 0:
            print(f"  [Alg.2] step {k + 1}/{T}  mean |N-r| so far "
                  f"{np.mean(np.abs(X[:, 1:k + 2, 0] - np.stack([r[:k + 1] for r in refs]))):.0f} rpm"
                  f"  ({time.perf_counter() - t_all:.0f} s)", flush=True)
    return dict(inputs=np.asarray(ins), targets=np.asarray(outs), T3=T3, X=X, U=U,
                refs=np.stack(refs), gpu_time=gpu_t, elapsed=time.perf_counter() - t_all,
                n_infeasible=solver.n_infeasible)


def sample_conditions(buffer: list, n: int, settings: Settings, rng: np.random.Generator,
                      frac_logged: float = 0.5):
    """Sample ``(u-, x, r)`` conditions for target regeneration (Alg. 3, line 10).

    States and previous inputs are drawn from the logged buffer (they reflect the
    current engine).  A fraction ``frac_logged`` keeps the logged reference
    segment; the rest get a random admissible reference (constant level, or one
    step inside the horizon) so that the controller sees set-point changes from
    every state.
    """
    s = settings
    idx = rng.integers(0, len(buffer), size=n)
    cond = np.zeros((n, 1 + 3 + s.Np))
    ulo = np.array([buffer[j].get("u_min", s.u_min) for j in idx])
    for i, j in enumerate(idx):
        b = buffer[j]
        cond[i, 0] = b["u_prev"]
        cond[i, 1:4] = b["x"]
        if rng.random() < frac_logged:
            cond[i, 4:] = b["ref"]
        else:
            lvl = rng.uniform(s.ref_lo, s.ref_lo + s.ref_span, size=2)
            cut = rng.integers(0, s.Np + 1)
            cond[i, 4:] = np.where(np.arange(s.Np) < cut, lvl[0], lvl[1])
    return cond, ulo


def label_conditions(cond: np.ndarray, engine: FFNN | TorchEngine, settings: Settings,
                     solver: CEMSolver, chunk: int = 64, u_min=None):
    """CEM-MPC labels ``u*`` for conditions ``[u-, x, r]`` against ``engine``.

    ``u_min`` (scalar or per condition) is the idle line in force when logged.
    """
    s = settings
    model = engine if isinstance(engine, TorchEngine) else TorchEngine(engine, solver.device)
    u_star = np.zeros(len(cond))
    feas = np.zeros(len(cond), dtype=bool)
    for c0 in range(0, len(cond), chunk):
        c = cond[c0:c0 + chunk]
        warm = np.repeat(c[:, :1], s.Np, axis=1)
        um = None if u_min is None else np.broadcast_to(np.asarray(u_min, float), (len(cond),))[c0:c0 + chunk]
        Ub, f = solver.solve(c[:, 1:4], c[:, 4:], c[:, 0], warm, model, u_min=um)
        u_star[c0:c0 + chunk] = Ub[:, 0]
        feas[c0:c0 + chunk] = f
    return u_star, feas


def dagger_labels(policy: FFNN, engine: FFNN | TorchEngine, settings: Settings, solver: CEMSolver,
                  X0: np.ndarray, U0: np.ndarray, refs: np.ndarray, *, u_min=None, beta: float = 0.0,
                  rng: np.random.Generator | None = None):
    """DAgger labels: roll ``policy`` out in closed loop on the engine *model* and label
    every visited condition ``[u-, x, r]`` with the CEM-MPC action on that model.

    ``X0`` (B,3) and ``U0`` (B,) are start states, ``refs`` (B, T + Np) the references.
    With probability ``beta`` the CEM action is applied instead of the policy's
    (mixing, first DAgger round).  The physics model is not used.
    Returns ``(conditions, labels)`` of the feasible solves.
    """
    from .controllers import limit_action

    s = settings
    model = engine if isinstance(engine, TorchEngine) else TorchEngine(engine, solver.device)
    rng = rng or np.random.default_rng(0)
    B = len(X0)
    T = refs.shape[1] - s.Np
    lo = np.broadcast_to(np.asarray(s.u_min if u_min is None else u_min, float), (B,)).copy()
    X, U = np.array(X0, float), np.array(U0, float)
    warm = np.repeat(U[:, None], s.Np, axis=1)
    C, L = [], []
    for k in range(T):
        rf = refs[:, k:k + s.Np]
        Ub, feas = solver.solve(X, rf, U, warm, model, u_min=lo)
        warm = CEMSolver.shift_warm(Ub)
        cond = np.c_[U, X, rf]
        C.append(cond[feas]); L.append(Ub[feas, 0])
        a = policy.predict(cond)[:, 0]
        a = np.array([limit_action(ai, ui, s, li) for ai, ui, li in zip(a, U, lo)])
        if beta > 0:
            m = rng.random(B) < beta
            a[m] = Ub[m, 0]
        with torch.no_grad():
            Y = model(torch.as_tensor(np.c_[a, X], device=model.device, dtype=torch.float32))
        X = Y[:, :3].double().cpu().numpy()
        U = a
    return np.concatenate(C), np.concatenate(L)


def random_reference_segments(start_levels: np.ndarray, n_steps: int, settings: Settings,
                              rng: np.random.Generator) -> np.ndarray:
    """References for DAgger roll-outs: hold the start level, then (with prob. 0.5)
    step once to a random admissible level."""
    s = settings
    B = len(start_levels)
    R = np.repeat(np.asarray(start_levels, float)[:, None], n_steps + s.Np, axis=1)
    for b in range(B):
        if rng.random() < 0.5:
            t = rng.integers(0, n_steps)
            R[b, t:] = rng.uniform(s.ref_lo, s.ref_lo + s.ref_span)
    return R
