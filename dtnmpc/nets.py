"""Feed-forward networks used for the engine model and the controller.

``y = denorm( W2 * tanh(W1 * norm(x) + b1) + b2 )`` (optionally with a second
tanh hidden layer) and affine normalisation of inputs and targets to [-1, 1].  The normalisation is
fixed when the network is first trained; fine-tuning only updates the weights,
continuing from the current parameters as required by the paper.

* :func:`engine_model`  -- ``[u, N, betaC, betaT] -> [N+, betaC+, betaT+, T03]`` (4-6-4)
* :func:`controller`    -- ``[u-, N, betaC, betaT, r1..rNp] -> u*``           (9-20-20-1)
"""

from __future__ import annotations

import copy
import io
import math

import numpy as np
import torch
from torch import nn

__all__ = ["FFNN", "engine_model", "controller"]


class FFNN(nn.Module):
    def __init__(self, n_in: int, n_hidden: int, n_out: int, *, seed: int | None = None,
                 kind: str = "", n_hidden2: int = 0):
        super().__init__()
        self.kind = kind
        self.n_in, self.n_hidden, self.n_out = n_in, n_hidden, n_out
        self.n_hidden2 = int(n_hidden2)           # 0: single hidden layer (paper); >0: two layers
        self.W1 = nn.Parameter(torch.zeros(n_hidden, n_in, dtype=torch.float64))
        self.b1 = nn.Parameter(torch.zeros(n_hidden, dtype=torch.float64))
        if self.n_hidden2:
            self.Wm = nn.Parameter(torch.zeros(self.n_hidden2, n_hidden, dtype=torch.float64))
            self.bm = nn.Parameter(torch.zeros(self.n_hidden2, dtype=torch.float64))
        H_last = self.n_hidden2 or n_hidden
        self.W2 = nn.Parameter(torch.zeros(n_out, H_last, dtype=torch.float64))
        self.b2 = nn.Parameter(torch.zeros(n_out, dtype=torch.float64))
        self.register_buffer("in_lo", torch.zeros(n_in, dtype=torch.float64))
        self.register_buffer("in_hi", torch.ones(n_in, dtype=torch.float64))
        self.register_buffer("out_lo", torch.zeros(n_out, dtype=torch.float64))
        self.register_buffer("out_hi", torch.ones(n_out, dtype=torch.float64))
        self.reset_parameters(seed)

    # ------------------------------------------------------------- init / norm
    def reset_parameters(self, seed: int | None = None) -> None:
        """Nguyen-Widrow initialisation."""
        g = torch.Generator().manual_seed(0 if seed is None else int(seed))
        H, n = self.n_hidden, self.n_in
        beta = 0.7 * H ** (1.0 / n)
        W = torch.rand(H, n, generator=g, dtype=torch.float64) * 2 - 1
        W = beta * W / W.norm(dim=1, keepdim=True)
        b = beta * torch.linspace(-1, 1, H, dtype=torch.float64) * torch.sign(W[:, 0])
        with torch.no_grad():
            self.W1.copy_(W)
            self.b1.copy_(b if H > 1 else torch.zeros(1, dtype=torch.float64))
            Hl = self.n_hidden2 or H
            if self.n_hidden2:
                self.Wm.copy_((torch.rand(Hl, H, generator=g, dtype=torch.float64) * 2 - 1)
                              * math.sqrt(3.0 / H))
                self.bm.copy_((torch.rand(Hl, generator=g, dtype=torch.float64) * 2 - 1) * 0.1)
            self.W2.copy_((torch.rand(self.n_out, Hl, generator=g, dtype=torch.float64) * 2 - 1)
                          / math.sqrt(Hl))
            self.b2.copy_(torch.rand(self.n_out, generator=g, dtype=torch.float64) * 2 - 1)

    def fit_normalisation(self, X, Y) -> None:
        X = torch.as_tensor(np.asarray(X), dtype=torch.float64)
        Y = torch.as_tensor(np.asarray(Y), dtype=torch.float64).reshape(len(X), -1)
        with torch.no_grad():
            self.in_lo.copy_(X.min(0).values)
            self.in_hi.copy_(X.max(0).values)
            self.out_lo.copy_(Y.min(0).values)
            self.out_hi.copy_(Y.max(0).values)

    def _span(self, lo, hi):
        return torch.where((hi - lo).abs() > 0, hi - lo, torch.ones_like(hi))

    def norm_in(self, X):
        return 2 * (X - self.in_lo) / self._span(self.in_lo, self.in_hi) - 1

    def norm_out(self, Y):
        return 2 * (Y - self.out_lo) / self._span(self.out_lo, self.out_hi) - 1

    def denorm_out(self, Yn):
        return (Yn + 1) / 2 * self._span(self.out_lo, self.out_hi) + self.out_lo

    # --------------------------------------------------------------- forward
    def forward_norm(self, Xn):
        h = torch.tanh(Xn @ self.W1.T + self.b1)
        if self.n_hidden2:
            h = torch.tanh(h @ self.Wm.T + self.bm)
        return h @ self.W2.T + self.b2

    def forward(self, X):
        """Physical units in, physical units out (rows are samples)."""
        return self.denorm_out(self.forward_norm(self.norm_in(X)))

    @torch.no_grad()
    def predict(self, X) -> np.ndarray:
        X = torch.as_tensor(np.atleast_2d(np.asarray(X, dtype=float)), dtype=torch.float64)
        return self.forward(X).numpy()

    # ------------------------------------------------- fast scalar evaluation
    def numpy_params(self) -> dict:
        """Plain numpy copies, for allocation-free inference on the main thread."""
        d = {k: v.detach().cpu().numpy().copy() for k, v in self.state_dict().items()}
        d["in_span"] = np.where(np.abs(d["in_hi"] - d["in_lo"]) > 0, d["in_hi"] - d["in_lo"], 1.0)
        d["out_span"] = np.where(np.abs(d["out_hi"] - d["out_lo"]) > 0,
                                 d["out_hi"] - d["out_lo"], 1.0)
        return d

    # ------------------------------------------------------------ persistence
    def clone(self) -> "FFNN":
        return copy.deepcopy(self)

    def to_bytes(self) -> bytes:
        buf = io.BytesIO()
        torch.save({"cfg": (self.n_in, self.n_hidden, self.n_out, self.kind, self.n_hidden2),
                    "state": self.state_dict()}, buf)
        return buf.getvalue()

    @classmethod
    def from_bytes(cls, b: bytes) -> "FFNN":
        d = torch.load(io.BytesIO(b), weights_only=False)
        n_in, n_h, n_out, kind = d["cfg"][:4]
        h2 = d["cfg"][4] if len(d["cfg"]) > 4 else 0
        net = cls(n_in, n_h, n_out, kind=kind, n_hidden2=h2)
        net.load_state_dict(d["state"])
        return net

    def save(self, path) -> None:
        with open(path, "wb") as f:
            f.write(self.to_bytes())

    @classmethod
    def load(cls, path) -> "FFNN":
        with open(path, "rb") as f:
            return cls.from_bytes(f.read())


def numpy_forward(p: dict, x: np.ndarray) -> np.ndarray:
    """Forward pass with parameters from :meth:`FFNN.numpy_params` (1-D input)."""
    xn = 2.0 * (x - p["in_lo"]) / p["in_span"] - 1.0
    h = np.tanh(p["W1"] @ xn + p["b1"])
    if "Wm" in p:
        h = np.tanh(p["Wm"] @ h + p["bm"])
    yn = p["W2"] @ h + p["b2"]
    return (yn + 1.0) * 0.5 * p["out_span"] + p["out_lo"]


def engine_model(n_hidden: int = 6, seed: int | None = 0) -> FFNN:
    return FFNN(4, n_hidden, 4, seed=seed, kind="engine")


def controller(n_in: int = 9, n_hidden: int = 10, seed: int | None = 0, n_hidden2: int = 0) -> FFNN:
    return FFNN(n_in, n_hidden, 1, seed=seed, kind="controller", n_hidden2=n_hidden2)
