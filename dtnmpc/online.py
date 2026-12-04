"""Online phase: the dual-threaded runtime (Algorithm 3, Fig. 4).

Main thread (this process)
    Paced at ``Ts / time_scale``.  At each sampling instant it (1) adopts a
    promoted controller if one has arrived -- between two samples, by swapping
    a reference, so the hand-over is atomic; (2) evaluates the active surrogate
    pi (single forward pass; the only timed part, "action time"); (3) applies
    u to the plant; (4) hands the tuple ``(x_k, u_{k-1}, u_k, r_k, x_{k+1},
    T03)`` to the side thread through a non-blocking queue; (5) logs the step.

Side thread (a separate process)
    Owns copies of f_hat and pi, the GPU, and the adaptation policy
    (:mod:`dtnmpc.adaptation`).  It runs completely off the critical path; the
    main thread never waits for it.  A separate *process* is used rather than
    a Python thread so that the interpreter lock and the GPU/BLAS work of the
    side thread cannot stall the control loop; optionally the two are pinned
    to disjoint CPU cores.

Tuples arriving while a refinement cycle is running are queued (never dropped)
and consumed when the cycle finishes.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import queue
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .config import Health, Settings
from .controllers import limit_action
from .nets import FFNN, numpy_forward
from .plant import PhysicsPlant, PlantDiverged

__all__ = ["HealthProfile", "OnlineResult", "run_online"]


# ------------------------------------------------------------------ health profile
@dataclass
class HealthProfile:
    """Plant health over time: constant, or a linear ramp h_from -> h_to."""

    h_from: Health
    h_to: Health
    ramp_steps: int = 0          # 0: constant h_to from the first step
    start: int = 0

    def __call__(self, k: int) -> Health:
        if self.ramp_steps <= 0:
            return self.h_to
        g = (k - self.start) / max(self.ramp_steps - 1, 1)
        return self.h_from.lerp(self.h_to, g)


# ----------------------------------------------------------------------- side
def _side_main(settings_dict, engine_b, ctrl_b, in_q, out_q, device, seed, force_cycles, cores,
               torch_threads):
    if cores:
        try:
            os.sched_setaffinity(0, cores)
        except (AttributeError, OSError):
            pass
    import torch

    torch.set_num_threads(torch_threads)
    from .adaptation import make_policy
    from .cem import CEMSolver

    s = Settings.from_dict(settings_dict)
    t_ref = time.perf_counter()

    def emit(kind, payload):
        payload = dict(payload)
        payload["wall"] = time.perf_counter() - t_ref
        out_q.put((kind, payload))

    solver = CEMSolver(s, device=device, seed=seed)
    policy = make_policy(s, FFNN.from_bytes(engine_b), FFNN.from_bytes(ctrl_b), solver, emit,
                         seed=seed, force_cycles=force_cycles)
    emit("side_ready", {"device": str(solver.device), "policy": s.adapt.policy})
    while True:
        item = in_q.get()
        if item is None:
            break
        policy.ingest(item)
    emit("final", policy.final_models())


# ---------------------------------------------------------------------- result
@dataclass
class OnlineResult:
    steps: dict                 # per-step arrays
    events: list                # side-thread events (kind, payload)
    final_engine: FFNN | None
    final_ctrl: FFNN | None
    meta: dict = field(default_factory=dict)

    def summary(self) -> dict:
        st = self.steps
        at = st["action_time"]
        per = self.meta["period"]
        err = np.abs(st["N_next"] - st["ref"])
        promos = [p for k, p in self.events if k == "promote"]
        return {
            "steps": int(len(at)),
            "action_time_mean_ms": float(1e3 * at.mean()),
            "action_time_p99_ms": float(1e3 * np.percentile(at, 99)),
            "action_time_max_ms": float(1e3 * at.max()),
            "loop_time_max_ms": float(1e3 * st["loop_time"].max()),
            "deadline_misses": int(np.sum(st["loop_time"] > per)),
            "mean_rpm_error": float(err.mean()),
            "mean_rpm_error_last_quarter": float(err[3 * len(err) // 4:].mean()),
            "max_T3_K": float(np.nanmax(st["T3"])),
            "max_du": float(np.max(np.abs(st["u"] - st["u_prev"]))),
            "controller_replacements": int(sum("ctrl" in p for p in promos)),
            "engine_refinements": int(sum("engine" in p for p in promos)),
        }

    def save(self, folder):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        np.savez(folder / "steps.npz", **self.steps)
        cols = list(self.steps)
        arr = np.column_stack([np.asarray(self.steps[c], dtype=float) for c in cols])
        np.savetxt(folder / "steps.csv", arr, delimiter=",", header=",".join(cols), comments="")
        ev = [{"kind": k, **{kk: vv for kk, vv in p.items() if not isinstance(vv, bytes)}}
              for k, p in self.events]
        (folder / "events.json").write_text(json.dumps(ev, indent=1, default=float))
        (folder / "summary.json").write_text(json.dumps({**self.summary(), **self.meta},
                                                        indent=1, default=str))
        if self.final_engine is not None:
            self.final_engine.save(folder / "engine_final.pt")
        if self.final_ctrl is not None:
            self.final_ctrl.save(folder / "controller_final.pt")


# ------------------------------------------------------------------------- main
def run_online(settings: Settings, engine: FFNN, ctrl: FFNN, ref: np.ndarray, *,
               health: HealthProfile, n_steps: int | None = None, time_scale: float = 1.0,
               side: bool = True, device: str | None = None, seed: int = 0,
               force_cycles: bool = False, limiter: bool = True, pin_cores: bool = True,
               torch_threads: int = 4, wait_final: float = 600.0, verbose_every: int = 500,
               inject: dict | None = None) -> OnlineResult:
    """Run the main thread against the physics plant with the side thread attached.

    ``inject = {"step": k, "ctrl": FFNN}`` replaces the active controller at step
    ``k`` (poor-replacement test).
    """
    s = settings
    period = s.Ts / float(time_scale)
    n = len(ref) - s.Np - 1 if n_steps is None else min(n_steps, len(ref) - s.Np - 1)
    ncpu = os.cpu_count() or 2
    main_core, side_cores = {0}, set(range(1, ncpu)) if ncpu > 1 else None
    if pin_cores and ncpu > 1:
        try:
            os.sched_setaffinity(0, main_core)
        except (AttributeError, OSError):
            pass

    ctx = mp.get_context("spawn")
    in_q, out_q = ctx.Queue(), ctx.Queue()
    proc = None
    if side:
        proc = ctx.Process(target=_side_main, daemon=True,
                           args=(s.to_dict(), engine.to_bytes(), ctrl.to_bytes(), in_q, out_q,
                                 device, seed, force_cycles,
                                 side_cores if pin_cores else None, torch_threads))
        proc.start()
        # wait until the side thread is up so that start-up cost does not pollute timing
        events = []
        while True:
            kind, payload = out_q.get(timeout=300)
            events.append((kind, payload))
            if kind == "side_ready":
                break
    else:
        events = []

    plant = PhysicsPlant(health(0), s.Ts)
    u_prev = s.u_min_at(health(0))
    x, _ = plant.initial_state(u_prev, health(0))
    flameout = None
    active = ctrl.numpy_params()
    active_id = 0
    rec = {k: np.zeros(n) for k in ("k", "wall", "ref", "N", "beta_c", "beta_t", "N_next", "T3",
                                    "u", "u_prev", "action_time", "plant_time", "loop_time",
                                    "lateness", "ctrl_id", "eta_c", "eta_t", "swap", "u_min")}
    final = None
    t0 = time.perf_counter()
    next_t = t0
    for k in range(n):
        # ---------------- pacing (sleep, then spin for the last ms) ---------
        while True:
            now = time.perf_counter()
            if now >= next_t:
                break
            if next_t - now > 2e-3:
                time.sleep(next_t - now - 1e-3)
        t_loop = time.perf_counter()
        rec["lateness"][k] = t_loop - next_t
        next_t += period
        # ---------------- adopt promoted controller (between samples) ------
        swapped = 0
        if side:
            while True:
                try:
                    kind, payload = out_q.get_nowait()
                except queue.Empty:
                    break
                if kind == "promote" and "ctrl" in payload:
                    active = FFNN.from_bytes(payload["ctrl"]).numpy_params()
                    active_id = payload["ctrl_id"]
                    swapped = 1
                    payload = {**payload, "applied_step": k}
                if kind == "final":
                    final = payload
                events.append((kind, payload))
        if inject is not None and k == inject["step"]:
            active = inject["ctrl"].numpy_params()
            active_id = -1
            swapped = 1
            events.append(("inject", {"step": k, "applied_step": k}))
        # ---------------- control action (timed) ---------------------------
        ref_seg = ref[k:k + s.Np]
        h = health(k)
        ulo = s.u_min_at(h)
        ta = time.perf_counter()
        z = np.empty(active["in_lo"].shape[0])
        z[0] = u_prev; z[1:4] = x; z[4:] = ref_seg
        u = float(numpy_forward(active, z)[0])
        if limiter:
            u = limit_action(u, u_prev, s, ulo)
        tb = time.perf_counter()
        u = max(u, ulo)                        # actuator minimum-flow stop
        # ---------------- plant -------------------------------------------
        try:
            x_next, t3 = plant.step(x, u, k + 1, h)
        except PlantDiverged:
            flameout = k
            events.append(("flameout", {"step": k}))
            print(f"  [online] FLAME-OUT at step {k}", flush=True)
            break
        tc = time.perf_counter()
        if side:
            in_q.put({"k": k, "x": x, "u_prev": u_prev, "u": u, "ref": np.asarray(ref_seg, float),
                      "x_next": x_next, "T3": t3, "u_min": ulo})
        for key, val in (("k", k), ("wall", t_loop - t0), ("ref", ref[k]), ("N", x[0]),
                         ("beta_c", x[1]), ("beta_t", x[2]), ("N_next", x_next[0]), ("T3", t3),
                         ("u", u), ("u_prev", u_prev), ("action_time", tb - ta),
                         ("plant_time", tc - tb), ("ctrl_id", active_id), ("eta_c", h.eta_c),
                         ("eta_t", h.eta_t), ("swap", swapped), ("u_min", ulo)):
            rec[key][k] = val
        rec["loop_time"][k] = time.perf_counter() - t_loop
        x, u_prev = x_next, u
        if verbose_every and (k + 1) % verbose_every == 0:
            e = np.mean(np.abs(rec["N_next"][:k + 1] - rec["ref"][:k + 1]))
            print(f"  [online] step {k + 1}/{n}  err {e:.0f} rpm  act {1e3 * rec['action_time'][:k + 1].mean():.3f} ms"
                  f"  ctrl#{active_id}  q={in_q.qsize() if hasattr(in_q, 'qsize') else '?'}", flush=True)

    # ---------------- shut down the side thread ------------------------------
    if side:
        in_q.put(None)
        deadline = time.perf_counter() + wait_final
        while final is None and time.perf_counter() < deadline:
            try:
                kind, payload = out_q.get(timeout=1.0)
            except queue.Empty:
                if not proc.is_alive():
                    break
                continue
            events.append((kind, payload))
            if kind == "final":
                final = payload
        proc.join(timeout=10)
        if proc.is_alive():
            proc.terminate()
    if pin_cores and ncpu > 1:
        try:
            os.sched_setaffinity(0, set(range(ncpu)))
        except (AttributeError, OSError):
            pass
    if flameout is not None:
        rec = {key: v[:flameout] for key, v in rec.items()}
    fe = FFNN.from_bytes(final["engine"]) if final else None
    fc = FFNN.from_bytes(final["ctrl"]) if final else None
    meta = {"period": period, "Ts": s.Ts, "time_scale": time_scale, "side": side,
            "policy": s.adapt.policy, "force_cycles": force_cycles, "limiter": limiter,
            "pin_cores": pin_cores, "n_steps": n, "flameout_step": flameout}
    return OnlineResult(rec, events, fe, fc, meta)
