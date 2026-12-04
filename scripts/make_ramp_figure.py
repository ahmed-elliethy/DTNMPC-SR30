"""Overview of the health-ramp runs h0 -> h_max (Fig. 9).

(a) rolling mean |N - r| of the adaptive runs vs the static nominal controller,
(b) alpha (N, T03) with the calibrated bands, (c) eps_k with its threshold.
Vertical markers: engine-model refinements (dashed) and controller replacements (dotted)
of the proposed rules.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from _common import RESULTS_ROOT, MODELS_ROOT

from dtnmpc.plots import C, INK, INK2, plt, save, _limit

RUNS = [("ramp_revised", "Proposed rules", C[0]),
        ("ramp_paper", "Buffer-triggered", C[1]),
        ("ramp_static", "Fixed controller (NN-MPC-O)", C[2])]


def rolling(e, w):
    c = np.cumsum(np.r_[0, e])
    return (c[w:] - c[:-w]) / w


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", default=str(RESULTS_ROOT))
    p.add_argument("--models", default=str(MODELS_ROOT))
    p.add_argument("--window", type=int, default=400)
    a = p.parse_args(argv)
    on = Path(a.results) / "online"
    th = json.loads((Path(a.models) / "thresholds.json").read_text())
    fig, ax = plt.subplots(3, 1, figsize=(7.6, 7.2), sharex=True)
    for tag, lab, col in RUNS:
        f = on / tag / "steps.npz"
        if not f.exists():
            continue
        d = np.load(f)
        e = np.abs(d["N_next"] - d["ref"])
        r = rolling(e, a.window)
        ax[0].plot(np.arange(a.window, len(e) + 1), r, color=col, label=f"{lab} (mean {e.mean():.0f})")
    ax[0].set_ylabel("Rolling |N - r| [rpm]")
    ax[0].set_title(f"{a.window}-sample rolling mean", loc="right", fontsize=8, color=INK2)
    ax[0].legend(loc="upper left", fontsize=8)
    ev = json.loads((on / "ramp_revised" / "events.json").read_text())
    al = [(e["step"], e["alpha"]) for e in ev if e["kind"] == "alpha"]
    ep = [(e["step"], e["eps_k"]) for e in ev if e["kind"] == "eps"]
    ax[1].plot(*zip(*al), "-o", color=C[0], ms=4)
    for v, lab in ((th["alpha_keep"], "collect"), (th["alpha_refine_now"], "refine now")):
        _limit(ax[1], v, f"{lab} ({v:.2f} %)")
    ax[1].set_ylabel("alpha (N, T03) [%]")
    ax[2].plot(*zip(*ep), "-o", color=C[0], ms=4)
    _limit(ax[2], th["eps_pct"], f"epsilon ({th['eps_pct']:.2f} %)")
    ax[2].set_ylabel("eps_k [%]")
    ax[2].set_xlabel("Sample (health ramps linearly from h0 to h_max)")
    for kind, ls in (("refine", "--"), ("replace", ":")):
        for e in ev:
            if e["kind"] == kind:
                for x in ax:
                    x.axvline(e["step"], color=INK2 if kind == "refine" else INK, lw=0.7, ls=ls)
    ax[0].set_title("Dashed: engine model refined; dotted: controller replaced (proposed rules)",
                    loc="left", fontsize=9, color=INK2)
    for x, lab in zip(ax, "abc"):
        x.text(-0.1, 1.02, f"({lab})", transform=x.transAxes, color=INK, fontweight="bold")
    fig.align_ylabels(ax)
    save(fig, Path(a.results) / "figures" / "fig_ramp_overview")
    print("written", Path(a.results) / "figures" / "fig_ramp_overview.png")


if __name__ == "__main__":
    main()
