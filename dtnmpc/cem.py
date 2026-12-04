"""Batched Cross-Entropy-Method MPC on the data-driven engine model.

MPC problem of Section 4 solved by CEM on the GPU:

    min_U  sum_k  w_t (N_k - r_k)^2 + w_u u_k^2 + w_du (u_k - u_{k-1})^2
    s.t.   x_{k+1} = f_hat(x_k, u_k),  u_min <= u_k <= u_max,  |du_k| <= du_max,
           T03_k <= T_limit,  N_min <= N_k <= N_max   (infeasible -> cost = Inf)

Bounds and rate limits are enforced by projection; the output constraints by
assigning infinite cost.  All episodes of a batch are optimised together.
"""

from __future__ import annotations

import numpy as np
import torch

from .config import CEMSettings, Settings
from .nets import FFNN

__all__ = ["TorchEngine", "CEMSolver", "NoFeasibleSequence", "default_device"]


def default_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class NoFeasibleSequence(RuntimeError):
    pass


class TorchEngine:
    """Float32 device copy of an engine model for batched prediction."""

    def __init__(self, nets, device=None):
        nets = [nets] if isinstance(nets, FFNN) else list(nets)
        self.device = default_device() if device is None else torch.device(device)
        self.params = [self._prep(n) for n in nets]
        self.weights = [1.0] + [0.0] * (len(nets) - 1)

    def _prep(self, net: FFNN):
        f = lambda t: t.detach().to(self.device, torch.float32)
        span = lambda lo, hi: torch.where((hi - lo).abs() > 0, hi - lo, torch.ones_like(hi))
        return dict(W1=f(net.W1), b1=f(net.b1), W2=f(net.W2), b2=f(net.b2),
                    in_lo=f(net.in_lo), in_span=f(span(net.in_lo, net.in_hi)),
                    out_lo=f(net.out_lo), out_span=f(span(net.out_lo, net.out_hi)))

    @staticmethod
    def _fwd(p, Z):
        Zn = 2 * (Z - p["in_lo"]) / p["in_span"] - 1
        Yn = torch.tanh(Zn @ p["W1"].T + p["b1"]) @ p["W2"].T + p["b2"]
        return (Yn + 1) * 0.5 * p["out_span"] + p["out_lo"]

    def __call__(self, Z: torch.Tensor) -> torch.Tensor:
        """``Z[..., 4] = [u, N, betaC, betaT]`` -> ``[..., 4] = [N+, bC+, bT+, T03]``."""
        out = None
        for w, p in zip(self.weights, self.params):
            if w == 0.0:
                continue
            y = w * self._fwd(p, Z)
            out = y if out is None else out + y
        return out


class CEMSolver:
    def __init__(self, settings: Settings, cem: CEMSettings | None = None, *, device=None,
                 seed: int = 1):
        self.s = settings
        self.c = settings.cem if cem is None else cem
        self.device = default_device() if device is None else torch.device(device)
        self.gen = torch.Generator(device=self.device).manual_seed(int(seed))
        self.n_infeasible = 0

    # ------------------------------------------------------------ projection
    def _project(self, U: torch.Tensor, up: torch.Tensor, ulo=None) -> torch.Tensor:
        """Sequential box + rate projection. ``U[..., Np]``, ``up`` broadcastable to ``U[..., 0]``."""
        s = self.s
        out = torch.empty_like(U)
        prev = up
        for k in range(U.shape[-1]):
            lo = torch.clamp(prev - s.du_max, min=s.u_min) if ulo is None else \
                torch.maximum(prev - s.du_max, ulo)
            hi = torch.clamp(prev + s.du_max, max=s.u_max)
            out[..., k] = torch.minimum(torch.maximum(U[..., k], lo), hi)
            prev = out[..., k]
        return out

    # ------------------------------------------------------------------ cost
    def cost(self, U, x0, ref, up, model: TorchEngine):
        """``U`` (B,P,Np), ``x0`` (B,3), ``ref`` (B,Np), ``up`` (B,) -> J (B,P)."""
        s = self.s
        B, P, Np = U.shape
        X = x0[:, None, :].expand(B, P, 3)
        J = torch.zeros(B, P, device=U.device, dtype=U.dtype)
        prev = up[:, None].expand(B, P)
        bad = torch.zeros(B, P, dtype=torch.bool, device=U.device)
        for k in range(Np):
            Uk = U[..., k]
            Y = model(torch.cat([Uk[..., None], X], dim=-1))
            Nk, T3 = Y[..., 0], Y[..., 3]
            J = J + s.w_track * (Nk - ref[:, k:k + 1]) ** 2 + s.w_u * Uk ** 2 \
                + s.w_du * (Uk - prev) ** 2
            bad |= ~torch.isfinite(T3) | (T3 > s.T3_mpc_limit) | (Nk < s.N_min) | (Nk > s.N_max)
            X = Y[..., :3]
            prev = Uk
        return torch.where(bad, torch.full_like(J, float("inf")), J)

    # ----------------------------------------------------------------- solve
    @torch.no_grad()
    def solve(self, x0, ref, u_prev, warm, model: TorchEngine, u_min=None):
        """Optimise a batch.

        Parameters are numpy arrays: ``x0`` (B,3), ``ref`` (B,Np), ``u_prev`` (B,),
        ``warm`` (B,Np); optional ``u_min`` (scalar or (B,)) is the idle line
        (defaults to ``settings.u_min``).  Returns ``(U_best (B,Np), feasible (B,) bool)``.
        """
        c, s = self.c, self.s
        dev, dt = self.device, torch.float32
        x0 = torch.as_tensor(np.atleast_2d(x0), device=dev, dtype=dt)
        ref = torch.as_tensor(np.atleast_2d(ref), device=dev, dtype=dt)
        up = torch.as_tensor(np.atleast_1d(u_prev), device=dev, dtype=dt).reshape(-1)
        ulo = None
        if u_min is not None:
            ulo = torch.as_tensor(np.broadcast_to(np.asarray(u_min, float), up.shape).copy(),
                                  device=dev, dtype=dt)
        mu = torch.as_tensor(np.atleast_2d(warm), device=dev, dtype=dt).clone()
        B, Np = mu.shape
        P = c.population
        n_elite = max(2, int(round(c.elite_frac * P)))
        mu = self._project(mu, up, ulo)
        sigma = torch.full((B, Np), c.sigma0, device=dev, dtype=dt)
        a = c.smoothing
        for _ in range(c.iterations):
            noise = torch.randn(B, P, Np, device=dev, dtype=dt, generator=self.gen)
            U = mu[:, None, :] + sigma[:, None, :] * noise
            U[:, 0, :] = mu
            U = self._project(U, up[:, None], None if ulo is None else ulo[:, None])
            J = self.cost(U, x0, ref, up, model)
            thr = torch.kthvalue(J, n_elite, dim=1).values[:, None]
            mask = (torch.isfinite(J) & (J <= thr)).to(dt)[..., None]   # B,P,1
            n = mask.sum(1).clamp(min=1.0)                                # B,1
            m = (U * mask).sum(1) / n
            sd = torch.sqrt((((U - m[:, None, :]) ** 2) * mask).sum(1) / (n - 1).clamp(min=1.0))
            mu = self._project(a * m + (1 - a) * mu, up, ulo)
            sigma = torch.clamp(a * sd + (1 - a) * sigma, min=c.sigma_min)
        minJ, idx = J.min(dim=1)
        best = U[torch.arange(B, device=dev), idx].double().cpu().numpy()
        feasible = torch.isfinite(minJ).cpu().numpy()
        if not feasible.all():
            self.n_infeasible += int((~feasible).sum())
            if c.on_infeasible == "raise":
                raise NoFeasibleSequence("no feasible CEM sequence for at least one episode")
            upn = np.atleast_1d(np.asarray(u_prev, dtype=float))
            best[~feasible] = upn[~feasible, None]
        return best, feasible

    @staticmethod
    def shift_warm(U_best: np.ndarray) -> np.ndarray:
        """``[Uopt(2:end); Uopt(end)]``."""
        return np.concatenate([U_best[:, 1:], U_best[:, -1:]], axis=1)
