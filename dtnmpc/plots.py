"""Paper figures (static matplotlib, PNG 300 dpi + PDF)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# categorical order (fixed, never cycled) and chrome inks
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.6,
    "legend.frameon": False, "axes.titlecolor": INK, "axes.titlesize": 11,
})

__all__ = ["save", "closed_loop_figure", "online_figure", "alpha_figure"]


def save(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def _limit(ax, y, label):
    ax.axhline(y, color=INK2, ls="--", lw=1.0)
    ax.annotate(label, (1.0, y), xycoords=("axes fraction", "data"), ha="right", va="bottom",
                color=INK2, fontsize=8)


def closed_loop_figure(res, settings, path, title=None):
    """Speed vs reference, fuel flow and T03 for one method (Fig. main/ablation)."""
    n = res.n
    k = np.arange(1, n + 1)
    fig, ax = plt.subplots(3, 1, figsize=(7.2, 6.0), sharex=True)
    ax[0].plot(k, res.X[1:, 0], color=C[0], label="Actual")
    ax[0].plot(k, res.ref, color=C[1], lw=1.2, label="Reference")
    ax[0].set_ylabel("Shaft speed [rpm]")
    ax[0].legend(loc="lower right", ncol=2)
    ax[0].set_title(title or res.name, loc="left")
    ax[1].plot(k, res.U[1:], color=C[0])
    _limit(ax[1], settings.u_max, "u max"); _limit(ax[1], settings.u_min, "u min")
    ax[1].set_ylabel("Fuel flow [kg/s]")
    ax[2].plot(k, res.T3, color=C[0])
    _limit(ax[2], settings.T3_max, f"{settings.T3_max:.0f} K (T03 max)")
    if settings.T3_constraint:
        _limit(ax[2], settings.T3_limit, f"{settings.T3_limit:.0f} K (data-driven MPC limit)")
    ax[2].set_ylabel("T03 [K]")
    ax[2].set_xlabel("Sample")
    for a, lab in zip(ax, "abc"):
        a.text(-0.1, 1.02, f"({lab})", transform=a.transAxes, color=INK, fontweight="bold")
    fig.align_ylabels(ax)
    save(fig, path)


def online_figure(result, settings, path, baseline=None):
    """Dual-thread run: speed/ref, fuel, T03, health, with controller-swap markers."""
    st = result.steps
    k = st["k"] + 1
    swaps = k[st["swap"] > 0]
    refines = [p["step"] + 1 for kind, p in result.events
               if kind == "promote" and "engine" in p]
    fig, ax = plt.subplots(4, 1, figsize=(7.6, 8.0), sharex=True)
    ax[0].plot(k, st["N_next"], color=C[0], label="Adaptive (dual-thread)")
    if baseline is not None:
        ax[0].plot(k[: baseline.n], baseline.X[1:, 0], color=C[2], lw=1.0, label="Static NN-MPC-O")
    ax[0].plot(k, st["ref"], color=C[1], lw=1.0, label="Reference")
    ax[0].set_ylabel("Shaft speed [rpm]")
    ax[0].legend(loc="lower right", ncol=3, fontsize=8)
    ax[1].plot(k, st["u"], color=C[0])
    ax[1].set_ylabel("Fuel flow [kg/s]")
    ax[2].plot(k, st["T3"], color=C[0])
    _limit(ax[2], settings.T3_max, f"{settings.T3_max:.0f} K (T03 max)")
    if settings.T3_constraint:
        _limit(ax[2], settings.T3_limit, f"{settings.T3_limit:.0f} K (data-driven MPC limit)")
    ax[2].set_ylabel("T03 [K]")
    ax[3].plot(k, st["eta_c"], color=C[0], label="eta_C")
    ax[3].plot(k, st["eta_t"], color=C[1], label="eta_T")
    ax[3].set_ylabel("Plant health")
    ax[3].legend(loc="center right", ncol=2, fontsize=8)
    ax[3].set_xlabel("Sample")
    for a in ax:
        for s_ in swaps:
            a.axvline(s_, color=INK, lw=0.8, ls=":")
        for r_ in refines:
            a.axvline(r_, color=INK2, lw=0.6, ls="--")
    ax[0].set_title("Dotted: controller promoted to main thread; dashed: engine model refined",
                    loc="left", fontsize=9, color=INK2)
    for a, lab in zip(ax, "abcd"):
        a.text(-0.1, 1.02, f"({lab})", transform=a.transAxes, color=INK, fontweight="bold")
    fig.align_ylabels(ax)
    save(fig, path)


def alpha_figure(levels, alpha, path, thresholds=(4, 16, 32), alpha_meas=None, labels=None,
                 err=None, ylabel="alpha [%]", xlabel="Degradation [% of h0 -> h_d]"):
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    if err is None:
        ax.plot(levels, alpha, "-o", color=C[0], ms=5, label="alpha (all outputs)")
    else:
        ax.errorbar(levels, alpha, yerr=err, fmt="-o", color=C[0], ms=5, capsize=3)
    if alpha_meas is not None:
        ax.plot(levels, alpha_meas, "-s", color=C[1], ms=5, label="alpha (N, T03 only)")
        ax.legend(loc="upper left")
    labels = labels or [f"{t} %" for t in thresholds]
    for t_, lab in zip(thresholds, labels):
        _limit(ax, t_, f"{lab} ({t_:.3g} %)")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    save(fig, path)
