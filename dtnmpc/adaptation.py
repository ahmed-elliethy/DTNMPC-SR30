"""Side-thread adaptation policies.

Both policies consume the closed-loop tuples logged by the main thread, one at a
time (:meth:`ingest`), and call ``emit(kind, payload)`` to report events and to
hand a promoted controller (and engine model) back to the main thread.

:class:`RevisedPolicy` -- the proposed rules (Section 4.2; ``policy="revised"``)
    Rule 1 (engine model, alpha every K steps over the last K tuples):
    alpha < T_alpha: keep; T_alpha..T_now: collect filtered samples, refine at
    N_trig; T_now..T_susp: refine now with the samples collected since the last
    refinement; >= T_susp: suspend adaptation and flag for maintenance.
    Rule 2 (controller): label the logged states with CEM on the current model,
    eps_k = mean relative action discrepancy over the last K steps; if
    eps_k > eps fine-tune pi on the new labels, perturbed conditions and a replay
    memory (followed by DAgger rounds) and replace it.  The thresholds come from
    the commissioning calibration (``models/thresholds.json``).

:class:`PaperPolicy` -- buffer-triggered baseline (``policy="paper"``)
    buffer ``D_e^new``; when ``|D_e^new| >= N_trig``: fine-tune f_hat -> f_hat+,
    sample ``N_d`` conditions and label them by CEM-MPC on f_hat+, fine-tune
    pi -> pi+, promote (pi+, f_hat+) iff the validation error of pi+ <= val_eps,
    clear the buffer.  Adapts regardless of the measured mismatch.
"""

from __future__ import annotations

import json
import time
from collections import deque

import numpy as np

from .cem import CEMSolver
from .config import Settings
from .datagen import dagger_labels, label_conditions, random_reference_segments, sample_conditions
from .nets import FFNN
from .train import train_lm

__all__ = ["alpha_error", "SampleFilter", "eps_k", "PaperPolicy", "RevisedPolicy", "make_policy"]


def alpha_error(engine: FFNN, Z: np.ndarray, Y: np.ndarray, outputs=(0, 1, 2, 3)):
    """alpha = max over outputs of the mean percentage prediction error (alpha study).

    Returns ``(alpha, per_output)``; ``Z = [u, x]``, ``Y = [x+, T03]``.
    """
    P = engine.predict(Z)
    E = 100.0 * np.abs(P - Y) / np.maximum(np.abs(Y), 1e-9)
    per = E.mean(axis=0)
    return float(per[list(outputs)].max()), per


class SampleFilter:
    """Reject near-duplicates: rho > rho_max AND max|d| < d_max vs recent samples."""

    def __init__(self, rho_max=0.995, d_max=0.05, window=20):
        self.rho_max, self.d_max = rho_max, d_max
        self.recent: deque = deque(maxlen=window)

    def accept(self, z: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> bool:
        v = (z - lo) / np.where(hi - lo > 0, hi - lo, 1.0)
        if self.recent:
            V = np.stack(self.recent)
            dist = np.abs(V - v).max(axis=1)
            a = V - V.mean(axis=1, keepdims=True)
            b = v - v.mean()
            rho = (a @ b) / np.maximum(np.sqrt((a ** 2).sum(1) * (b ** 2).sum()), 1e-12)
            if np.any((rho > self.rho_max) & (dist < self.d_max)):
                return False
        self.recent.append(v)
        return True


def eps_k(u: np.ndarray, u_star: np.ndarray, delta: float = 2.22e-16) -> float:
    return float(100.0 * np.mean(np.abs(u - u_star) / np.maximum(np.abs(u_star), delta)))


class _Base:
    def __init__(self, settings: Settings, engine: FFNN, ctrl: FFNN, solver: CEMSolver, emit,
                 *, seed: int = 0):
        self.s = settings
        self.a = settings.adapt
        self.engine = engine
        self.ctrl = ctrl
        self.solver = solver
        self.emit = emit
        self.rng = np.random.default_rng(seed)
        self.ctrl_id = 0
        self.engine_id = 0
        self.n_seen = 0
        self.cycle = 0

    # helpers ---------------------------------------------------------------
    @staticmethod
    def _zy(samples):
        Z = np.array([np.r_[b["u"], b["x"]] for b in samples])
        Y = np.array([np.r_[b["x_next"], b["T3"]] for b in samples])
        return Z, Y

    def _refine_engine(self, samples):
        Z, Y = self._zy(samples)
        f_new = self.engine.clone()
        rep = train_lm(f_new, Z, Y, epochs=self.a.engine_epochs, max_fail=20, min_grad=0.0,
                       seed=self.cycle)
        return f_new, rep

    def _finetune_ctrl(self, C, u_star):
        pi_new = self.ctrl.clone()
        rep = train_lm(pi_new, C, u_star, epochs=self.a.controller_epochs,
                       max_fail=self.a.controller_max_fail,
                       seed=1000 + self.cycle)
        return pi_new, rep

    def _promote(self, step, *, engine=False, ctrl=False, info=None):
        payload = {"step": step, "info": info or {}}
        if ctrl:
            self.ctrl_id += 1
            payload["ctrl"] = self.ctrl.to_bytes()
            payload["ctrl_id"] = self.ctrl_id
        if engine:
            self.engine_id += 1
            payload["engine"] = self.engine.to_bytes()
            payload["engine_id"] = self.engine_id
        self.emit("promote", payload)

    def final_models(self):
        return {"engine": self.engine.to_bytes(), "ctrl": self.ctrl.to_bytes(),
                "ctrl_id": self.ctrl_id, "engine_id": self.engine_id}


class PaperPolicy(_Base):
    """Algorithm 3."""

    def __init__(self, *args, force_cycles: bool = False, **kw):
        super().__init__(*args, **kw)
        self.buffer: list = []
        self.force_cycles = force_cycles       # stress test: cycle back-to-back

    def ingest(self, b: dict):
        self.n_seen += 1
        self.buffer.append(b)
        if self.force_cycles and len(self.buffer) >= self.s.Np * 20:
            self.run_cycle(b["k"])
        elif len(self.buffer) >= self.a.n_trig:
            self.run_cycle(b["k"])

    def run_cycle(self, step):
        a = self.a
        self.cycle += 1
        t0 = time.perf_counter()
        self.emit("cycle_start", {"step": step, "cycle": self.cycle, "n_buffer": len(self.buffer)})
        f_new, rep_e = self._refine_engine(self.buffer)
        t1 = time.perf_counter()
        cond, ulo = sample_conditions(self.buffer, a.n_d, self.s, self.rng)
        u_star, feas = label_conditions(cond, f_new, self.s, self.solver, u_min=ulo)
        t2 = time.perf_counter()
        pi_new, rep_c = self._finetune_ctrl(cond[feas], u_star[feas])
        t3 = time.perf_counter()
        # validation criterion: normalised MSE of pi+ on its held-out (val+test) part
        held = np.nanmean([rep_c.val_mse, rep_c.test_mse])
        ok = bool(np.isfinite(held) and held <= a.val_eps)
        info = {"cycle": self.cycle, "n_buffer": len(self.buffer), "n_labels": int(feas.sum()),
                "engine_val_mse": rep_e.val_mse, "engine_epochs": rep_e.epochs,
                "ctrl_val_mse": rep_c.val_mse, "ctrl_test_mse": rep_c.test_mse,
                "ctrl_epochs": rep_c.epochs, "validation_error": float(held),
                "promoted": ok, "t_engine": t1 - t0, "t_targets": t2 - t1, "t_ctrl": t3 - t2,
                "t_total": t3 - t0}
        if ok:
            self.engine, self.ctrl = f_new, pi_new
            self._promote(step, engine=True, ctrl=True, info=info)
        self.emit("cycle_end", {"step": step, **info})
        self.buffer = []


class RevisedPolicy(_Base):
    """Rule 1 (alpha-governed model refinement) + Rule 2 (eps-governed controller)."""

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        K = self.a.check_every
        self.window: deque = deque(maxlen=K)
        self.collected: list = []        # filtered samples since last refinement
        self.labelled_C: list = []       # MPC-labelled conditions since last replacement
        self.labelled_u: list = []
        self.pending: list = []          # logged steps awaiting a label
        self.replay: deque = deque(maxlen=max(self.a.replay_size, 1))
        self.filter = SampleFilter(self.a.filter_rho, self.a.filter_dist, self.a.filter_window)
        self.phase = "keep"
        self.suspended = False
        self.alpha_outputs = tuple(self.a.alpha_outputs)
        self.observe = self.a.mode == "observe"
        th = {"alpha_keep": self.a.alpha_keep, "alpha_refine_now": self.a.alpha_refine_now,
              "alpha_suspend": self.a.alpha_suspend, "eps_pct": self.a.eps_pct,
              "source": "settings"}
        if self.a.thresholds_file:
            with open(self.a.thresholds_file) as f:
                cal = json.load(f)
            th.update({k: float(cal[k]) for k in ("alpha_keep", "alpha_refine_now",
                                                    "alpha_suspend", "eps_pct")})
            th["source"] = self.a.thresholds_file
            if "alpha_outputs" in cal:
                self.alpha_outputs = tuple(cal["alpha_outputs"])
        self.th = th
        self.emit("thresholds", {**th, "alpha_outputs": list(self.alpha_outputs),
                                 "mode": self.a.mode})

    def ingest(self, b: dict):
        self.n_seen += 1
        self.window.append(b)
        self.pending.append(b)
        if self.phase in ("collect", "refine_now") and not self.suspended and not self.observe:
            z = np.r_[b["u"], b["x"]]
            p = self.engine
            lo, hi = p.in_lo.numpy(), p.in_hi.numpy()
            if self.filter.accept(z, lo, hi):
                self.collected.append(b)
        if self.n_seen % self.a.check_every == 0:
            self.check(b["k"])

    def check(self, step):
        a = self.a
        t0 = time.perf_counter()
        # ---------------- Rule 1: engine model ----------------------------
        Z, Y = self._zy(list(self.window))
        alpha, per = alpha_error(self.engine, Z, Y, self.alpha_outputs)
        th = self.th
        if alpha < th["alpha_keep"]:
            phase = "keep"
        elif alpha < th["alpha_refine_now"]:
            phase = "collect"
        elif alpha < th["alpha_suspend"]:
            phase = "refine_now"
        else:
            phase = "suspend"
        self.phase = phase
        self.emit("alpha", {"step": step, "alpha": alpha, "per_output": per.tolist(),
                            "phase": phase, "n_collected": len(self.collected)})
        if phase == "suspend" and not self.observe:
            if not self.suspended:
                self.emit("flag", {"step": step, "reason": "alpha >= suspend threshold",
                                   "alpha": alpha})
            self.suspended = True
            self.pending = []
            return
        self.suspended = False
        refine = (phase == "collect" and len(self.collected) >= a.n_trig) or \
                 (phase == "refine_now" and len(self.collected) > 0)
        if refine and not self.observe:
            self.cycle += 1
            tr = time.perf_counter()
            f_new, rep = self._refine_engine(self.collected)
            self.engine = f_new
            self._promote(step, engine=True, info={"alpha": alpha, "n": len(self.collected)})
            self.emit("refine", {"step": step, "alpha": alpha, "n_samples": len(self.collected),
                                 "val_mse": rep.val_mse, "t": time.perf_counter() - tr})
            self.collected = []
        # ---------------- labels with the current model -------------------
        tl = time.perf_counter()
        C = np.array([np.r_[b["u_prev"], b["x"], b["ref"]] for b in self.pending])
        u_act = np.array([b["u"] for b in self.pending])
        ulo = np.array([b.get("u_min", self.s.u_min) for b in self.pending])
        lag = int(step - self.pending[0]["k"]) if self.pending else 0
        u_star, feas = label_conditions(C, self.engine, self.s, self.solver, u_min=ulo)
        e = eps_k(u_act[feas], u_star[feas], a.delta) if feas.any() else float("nan")
        new_C, new_u = list(C[feas]), list(u_star[feas])
        n_aug = 0
        if a.aug_per_check > 0 and self.pending and not self.observe:
            Ca, ula = sample_conditions(self.pending, a.aug_per_check, self.s, self.rng, frac_logged=0.0)
            ua, fa = label_conditions(Ca, self.engine, self.s, self.solver, u_min=ula)
            new_C += list(Ca[fa]); new_u += list(ua[fa]); n_aug = int(fa.sum())
        self.labelled_C.extend(new_C); self.labelled_u.extend(new_u)
        if a.replay_size > 0:
            self.replay.extend(zip(new_C, new_u))
        self.emit("eps", {"step": step, "eps_k": e, "n_labels": int(feas.sum()), "n_aug": n_aug,
                          "max_lag": lag, "t_label": time.perf_counter() - tl})
        self.pending = []
        # ---------------- Rule 2: controller --------------------------------
        if not self.observe and np.isfinite(e) and e > th["eps_pct"] and len(self.labelled_u) > 20:
            tc = time.perf_counter()
            if a.replay_size > 0:
                TC = np.array([c for c, _ in self.replay]); TU = np.array([u for _, u in self.replay])
            else:
                TC, TU = np.array(self.labelled_C), np.array(self.labelled_u)
            pi_new, rep = self._finetune_ctrl(TC, TU)
            # DAgger: label the states the new controller itself visits on the current model
            n_dag = 0
            for _ in range(a.dagger_rounds):
                if len(C) == 0:
                    break
                idx = self.rng.integers(0, len(C), size=a.dagger_rollouts)
                refs = random_reference_segments(C[idx, 4], a.dagger_steps, self.s, self.rng)
                Cn, Ln = dagger_labels(pi_new, self.engine, self.s, self.solver, C[idx, 1:4],
                                       C[idx, 0], refs, u_min=ulo[idx], rng=self.rng)
                if a.replay_size > 0:
                    self.replay.extend(zip(list(Cn), list(Ln)))
                TC, TU = np.concatenate([TC, Cn]), np.concatenate([TU, Ln])
                rep = train_lm(pi_new, TC, TU, epochs=a.controller_epochs,
                               max_fail=a.controller_max_fail, seed=2000 + self.cycle)
                n_dag += len(Ln)
            self.ctrl = pi_new
            self._promote(step, ctrl=True, info={"eps_k": e, "n": len(TU)})
            self.emit("replace", {"step": step, "eps_k": e, "n_samples": len(TU),
                                  "n_new": len(self.labelled_u), "n_dagger": n_dag,
                                  "val_mse": rep.val_mse, "t": time.perf_counter() - tc})
            self.labelled_C, self.labelled_u = [], []
        self.emit("check_done", {"step": step, "t_total": time.perf_counter() - t0})


def make_policy(settings: Settings, engine: FFNN, ctrl: FFNN, solver: CEMSolver, emit, **kw):
    if settings.adapt.policy == "paper":
        return PaperPolicy(settings, engine, ctrl, solver, emit, **kw)
    if settings.adapt.policy == "revised":
        kw.pop("force_cycles", None)
        return RevisedPolicy(settings, engine, ctrl, solver, emit, **kw)
    raise ValueError(settings.adapt.policy)
