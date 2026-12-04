"""Levenberg-Marquardt training for :class:`FFNN`.

* MSE on normalised targets, analytic Jacobian;
* ``mu`` schedule (1e-3, x0.1 on success, x10 on failure, max 1e10);
* random 70/15/15 split and early stopping after ``max_fail``
  consecutive validation increases, returning the best-validation weights;
* fine-tuning is the same routine started from the current parameters (the
  normalisation is *not* refitted).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .nets import FFNN

__all__ = ["TrainReport", "split_indices", "train_lm", "fit"]


@dataclass
class TrainReport:
    epochs: int
    train_mse: float
    val_mse: float
    test_mse: float
    stop: str
    seconds: float = 0.0

    def as_dict(self):
        return dict(self.__dict__)


def split_indices(n: int, ratios=(0.70, 0.15, 0.15), seed: int = 0):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_tr = int(round(ratios[0] * n))
    n_va = int(round(ratios[1] * n))
    return perm[:n_tr], perm[n_tr:n_tr + n_va], perm[n_tr + n_va:]


def _params(net: FFNN):
    if net.n_hidden2:
        return [net.W1, net.b1, net.Wm, net.bm, net.W2, net.b2]
    return [net.W1, net.b1, net.W2, net.b2]


def _flat(net: FFNN) -> torch.Tensor:
    return torch.cat([p.reshape(-1) for p in _params(net)]).detach().clone()


def _assign(net: FFNN, theta: torch.Tensor) -> None:
    if net.n_hidden2:
        i = 0
        with torch.no_grad():
            for p in _params(net):
                p.copy_(theta[i:i + p.numel()].reshape(p.shape)); i += p.numel()
        return
    H, n, O = net.n_hidden, net.n_in, net.n_out
    i = 0
    with torch.no_grad():
        net.W1.copy_(theta[i:i + H * n].reshape(H, n)); i += H * n
        net.b1.copy_(theta[i:i + H]); i += H
        net.W2.copy_(theta[i:i + O * H].reshape(O, H)); i += O * H
        net.b2.copy_(theta[i:i + O])


def _residual_jacobian(net: FFNN, Xn: torch.Tensor, Yn: torch.Tensor):
    """Residual e = y - t (S*O) and its Jacobian d e / d theta (S*O x P)."""
    if net.n_hidden2:
        return _residual_jacobian_autograd(net, Xn, Yn)
    S, n = Xn.shape
    H, O = net.n_hidden, net.n_out
    with torch.no_grad():
        h = torch.tanh(Xn @ net.W1.T + net.b1)                 # S x H
        y = h @ net.W2.T + net.b2                               # S x O
        e = (y - Yn).reshape(-1)                                # row-major: sample, output
        dh = 1 - h ** 2                                         # S x H
        # d y_o / d b1_j = W2[o, j] * dh_j        -> S x O x H
        g = net.W2.unsqueeze(0) * dh.unsqueeze(1)
        JW1 = (g.unsqueeze(-1) * Xn.unsqueeze(1).unsqueeze(1)).reshape(S, O, H * n)
        Jb1 = g
        eyeO = torch.eye(O, dtype=Xn.dtype)
        JW2 = (eyeO.unsqueeze(0).unsqueeze(-1) * h.unsqueeze(1).unsqueeze(1)).reshape(S, O, O * H)
        Jb2 = eyeO.unsqueeze(0).expand(S, O, O)
        J = torch.cat([JW1, Jb1, JW2, Jb2], dim=2).reshape(S * O, -1)
    return e, J


def _residual_jacobian_autograd(net: FFNN, Xn: torch.Tensor, Yn: torch.Tensor):
    """Generic residual / Jacobian (two hidden layers) via torch.func."""
    from torch.func import functional_call, jacrev, vmap

    names = ["W1", "b1", "Wm", "bm", "W2", "b2"]
    params = {k: getattr(net, k).detach() for k in names}

    def f(p, x):
        h = torch.tanh(x @ p["W1"].T + p["b1"])
        h = torch.tanh(h @ p["Wm"].T + p["bm"])
        return h @ p["W2"].T + p["b2"]

    with torch.no_grad():
        y = f(params, Xn)
    e = (y - Yn).reshape(-1)
    jac = vmap(jacrev(f), in_dims=(None, 0))(params, Xn)          # dict: S x O x shape
    S, O = Yn.shape
    J = torch.cat([jac[k].reshape(S, O, -1) for k in names], dim=2).reshape(S * O, -1)
    return e, J


def _mse(net: FFNN, Xn, Yn) -> float:
    if len(Xn) == 0:
        return float("nan")
    with torch.no_grad():
        return float(((net.forward_norm(Xn) - Yn) ** 2).mean())


def train_lm(net: FFNN, X, Y, *, epochs: int = 1000, max_fail: int = 6, min_grad: float = 1e-7,
             mu: float = 1e-3, mu_dec: float = 0.1, mu_inc: float = 10.0, mu_max: float = 1e10,
             ratios=(0.70, 0.15, 0.15), seed: int = 0, goal: float = 0.0) -> TrainReport:
    """Train (or fine-tune) ``net`` in place on physical-unit data ``X -> Y``."""
    import time

    t0 = time.perf_counter()
    X = torch.as_tensor(np.asarray(X, dtype=float), dtype=torch.float64)
    Y = torch.as_tensor(np.asarray(Y, dtype=float), dtype=torch.float64).reshape(len(X), -1)
    with torch.no_grad():
        Xn, Yn = net.norm_in(X), net.norm_out(Y)
    tr, va, te = split_indices(len(X), ratios, seed)
    Xtr, Ytr = Xn[tr], Yn[tr]
    Xva, Yva = Xn[va], Yn[va]
    Xte, Yte = Xn[te], Yn[te]

    theta = _flat(net)
    best_theta, best_val = theta.clone(), _mse(net, Xva, Yva)
    fails, stop, ep = 0, "max_epochs", 0
    perf = _mse(net, Xtr, Ytr)
    for ep in range(1, epochs + 1):
        e, J = _residual_jacobian(net, Xtr, Ytr)
        JtJ = J.T @ J
        Jte = J.T @ e
        if float(Jte.norm()) * 2 / e.numel() < min_grad:
            stop = "min_grad"; break
        I = torch.eye(JtJ.shape[0], dtype=JtJ.dtype)
        accepted = False
        while mu <= mu_max:
            try:
                d = torch.linalg.solve(JtJ + mu * I, Jte)
            except RuntimeError:
                mu *= mu_inc
                continue
            _assign(net, theta - d)
            new_perf = _mse(net, Xtr, Ytr)
            if np.isfinite(new_perf) and new_perf < perf:
                theta, perf = theta - d, new_perf
                mu *= mu_dec
                accepted = True
                break
            mu *= mu_inc
        _assign(net, theta)
        if not accepted:
            stop = "mu_max"; break
        if perf <= goal:
            stop = "goal"; break
        if len(va):
            v = _mse(net, Xva, Yva)
            if v < best_val:
                best_val, best_theta, fails = v, theta.clone(), 0
            else:
                fails += 1
                if fails >= max_fail:
                    stop = "max_fail"; break
        else:
            best_theta = theta.clone()
    if len(va):
        _assign(net, best_theta)
    return TrainReport(ep, _mse(net, Xtr, Ytr), _mse(net, Xva, Yva), _mse(net, Xte, Yte), stop,
                       time.perf_counter() - t0)


def fit(net: FFNN, X, Y, *, fine_tune: bool = False, **kw) -> TrainReport:
    """Fit normalisation (unless fine-tuning) and train with LM."""
    if not fine_tune:
        net.fit_normalisation(X, Y)
        net.reset_parameters(kw.get("seed", 0))
    return train_lm(net, X, Y, **kw)
