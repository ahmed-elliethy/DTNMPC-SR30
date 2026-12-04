"""Validation figures (model vs the measured SR-30 runs), written to PNG files.

No interactive backend is required.

    from sr30.plotting import plot_validation
    paths = plot_validation(sim, exp, outdir="figures")

Every figure returns its path so a caller can embed them in a document.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .experiment import ExperimentData, Simulation

__all__ = [
    "plot_validation",
    "plot_rpm",
    "plot_timing",
    "plot_power",
    "plot_iterations",
    "plot_component_maps",
    "plot_temperatures",
]

#: Consistent look.
_COLORS = {
    "exp": "#d62728",
    "model": "#1f77b4",
    "accent": "#2ca02c",
    "muted": "#7f7f7f",
}


def _new_figure(width: float = 9.0, height: float = 6.0):
    return plt.figure(figsize=(width, height), dpi=140)


def _save(fig, path: Path, show: bool) -> Path:
    fig.tight_layout()
    fig.savefig(path)
    if show:  # pragma: no cover - interactive convenience
        plt.show()
    plt.close(fig)
    return path


def _steps(sim: Simulation) -> np.ndarray:
    """Time stamp of every logged step (``results`` has one row per step)."""
    return sim.t[: sim.steps - 1]


def plot_rpm(sim: Simulation, exp: ExperimentData, *, show: bool = False) -> plt.Figure:
    """Figure 1: measured vs modelled shaft speed, plus the fuel-flow input."""
    fig = _new_figure(10.0, 7.0)
    ax1, ax2 = fig.subplots(2, 1, sharex=True)

    ax1.plot(exp.t, exp.rpm, color=_COLORS["exp"], lw=1.8, label="Experimental")
    ax1.plot(sim.t, sim.rpm_plot, color=_COLORS["model"], lw=1.8, label="Model")
    ax1.set_title("RPM Validation")
    ax1.set_ylabel("RPM")
    ax1.legend(loc="best")
    ax1.grid(alpha=0.3)

    ax2.plot(exp.t, exp.fuel_flow, color="black", lw=1.8)
    ax2.set_title("Experimental Fuel Flow")
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Fuel Flow (kg/s)")
    ax2.grid(alpha=0.3)
    return fig


def plot_timing(sim: Simulation, *, show: bool = False) -> plt.Figure:
    """Figure 2: wall-clock time of every model call."""
    fig = _new_figure(9.0, 5.0)
    ax = fig.subplots()
    ms = 1e3 * sim.comp_time
    ax.plot(np.arange(ms.size), ms, color=_COLORS["model"], lw=1.2)
    ax.axhline(1e3 * sim.t[1] - 1e3 * sim.t[0], color=_COLORS["muted"], ls="--",
               lw=1.0, label=f"sample period ({1e3*(sim.t[1]-sim.t[0]):.0f} ms)")
    ax.set_title("Computation Time per Step")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Time (ms)")
    ax.legend(loc="best")
    ax.grid(alpha=0.3)
    return fig


def plot_power(sim: Simulation, *, show: bool = False) -> plt.Figure:
    """Figures 3 and 4: power balance, residual shaft power and mass error."""
    t = _steps(sim)
    fig, axes = plt.subplots(3, 1, figsize=(9.5, 8.5), sharex=True, dpi=140)
    ax0, ax1, ax2 = axes

    ax0.plot(t, sim.column("TPower"), color=_COLORS["model"], lw=1.5, label="TPower")
    ax0.plot(t, sim.column("CPower"), color=_COLORS["exp"], lw=1.5, label="CPower")
    ax0.set_ylabel("Power (W)")
    ax0.legend(loc="best")
    ax0.grid(alpha=0.3)

    ax1.plot(t, sim.column("delta_power"), color=_COLORS["accent"], lw=1.4)
    ax1.set_ylabel(r"$\Delta$ Power (W)")
    ax1.grid(alpha=0.3)

    ax2.plot(t, sim.column("MassError"), color="black", lw=1.4)
    ax2.set_ylabel("Mass Error (%)")
    ax2.set_xlabel("Time (s)")
    ax2.grid(alpha=0.3)
    return fig


def plot_iterations(sim: Simulation, *, show: bool = False) -> plt.Figure:
    """Figure 5: Newton-Raphson iterations per step."""
    fig = _new_figure(9.0, 5.0)
    ax = fig.subplots()
    ax.plot(_steps(sim), sim.column("No_iteration"), color=_COLORS["model"], lw=1.2)
    ax.set_title("Newton Iterations per Step")
    ax.set_ylabel("Newton Iterations")
    ax.set_xlabel("Time (s)")
    ax.grid(alpha=0.3)
    return fig


def plot_component_maps(sim: Simulation, *, show: bool = False) -> plt.Figure:
    """Figure 6: pressure ratios, efficiencies and map betas."""
    t = _steps(sim)
    fig, axes = plt.subplots(3, 2, figsize=(10.0, 8.5), sharex=True, dpi=140)
    panel = axes.ravel()
    series = [
        ("PRc", r"$PR_c$"),
        ("EFF", r"$\eta_c$"),
        ("TPR", "TPR"),
        ("TEFF", r"$\eta_t$"),
    ]
    for ax, (name, label) in zip(panel, series):
        ax.plot(t, sim.column(name), lw=1.3)
        ax.set_ylabel(label)
        ax.grid(alpha=0.3)

    # The driver stores the *updated* betas, i.e. the state after each step.
    panel[4].plot(t, sim.beta_c[1:], lw=1.3, color=_COLORS["model"])
    panel[4].set_ylabel(r"$\beta_c$")
    panel[4].set_xlabel("Time (s)")
    panel[4].grid(alpha=0.3)

    panel[5].plot(t, sim.beta_t[1:], lw=1.3, color=_COLORS["accent"])
    panel[5].set_ylabel(r"$\beta_t$")
    panel[5].set_xlabel("Time (s)")
    panel[5].grid(alpha=0.3)
    return fig


def plot_temperatures(sim: Simulation, *, show: bool = False) -> plt.Figure:
    """Figure 7: temperatures, thrust and specific fuel consumption.

    Useful
    for the paper: turbine inlet temperature and thrust are the quantities the
    health estimate is supposed to explain.
    """
    t = _steps(sim)
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.0), dpi=140)

    axes[0, 0].plot(t, sim.column("T3_o"), lw=1.4, color=_COLORS["exp"])
    axes[0, 0].set_ylabel("T3 / TIT (K)")
    axes[0, 0].set_title("Turbine inlet temperature")

    axes[0, 1].plot(t, sim.column("T4_o"), lw=1.4, color=_COLORS["model"])
    axes[0, 1].set_ylabel("T4 (K)")
    axes[0, 1].set_title("Turbine outlet temperature")

    axes[1, 0].plot(t, sim.column("Thrust"), lw=1.4, color=_COLORS["accent"])
    axes[1, 0].set_ylabel("Thrust (N)")
    axes[1, 0].set_xlabel("Time (s)")

    axes[1, 1].plot(t, sim.column("SFC"), lw=1.4, color="black")
    axes[1, 1].set_ylabel("SFC (kg/(N h))")
    axes[1, 1].set_xlabel("Time (s)")

    for ax in axes.ravel():
        ax.grid(alpha=0.3)
    return fig


def plot_validation(
    sim: Simulation,
    exp: ExperimentData,
    *,
    outdir="figures",
    prefix: str | None = None,
    show: bool = False,
) -> dict[str, Path]:
    """Write every figure to ``outdir`` and return ``{name: path}``."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    prefix = exp.name if prefix is None else prefix

    figures = {
        "01_rpm": (plot_rpm(sim, exp, show=show), f"{prefix}_01_rpm.png"),
        "02_timing": (plot_timing(sim, show=show), f"{prefix}_02_timing.png"),
        "03_power": (plot_power(sim, show=show), f"{prefix}_03_power.png"),
        "04_iterations": (plot_iterations(sim, show=show), f"{prefix}_04_iterations.png"),
        "05_component_maps": (
            plot_component_maps(sim, show=show),
            f"{prefix}_05_component_maps.png",
        ),
        "06_temperatures": (
            plot_temperatures(sim, show=show),
            f"{prefix}_06_temperatures.png",
        ),
    }
    return {name: _save(fig, outdir / filename, show) for name, (fig, filename) in figures.items()}
