"""Experiment helpers: load measured data, run the plant, compute metrics."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.io import loadmat

from .engine import SR30Engine
from .results import RESULT_FIELDS, Results

__all__ = [
    "ExperimentData",
    "Simulation",
    "load_experiment",
    "simulate_open_loop",
    "ValidationMetrics",
    "validation_metrics",
    "METRIC_VARIANTS",
]

METRIC_VARIANTS = ("raw", "aligned")


@dataclass
class ExperimentData:
    """One open-loop fuel-flow record with the measured shaft speed."""

    name: str
    t: np.ndarray
    fuel_flow: np.ndarray
    rpm: np.ndarray

    def __len__(self) -> int:
        return int(self.fuel_flow.size)


@dataclass
class Simulation:
    """Result of :func:`simulate_open_loop`."""

    t: np.ndarray
    fuel_flow: np.ndarray
    N: np.ndarray
    beta_c: np.ndarray
    beta_t: np.ndarray
    results: np.ndarray  # (n_steps, 28)
    rpm_plot: np.ndarray  # state after each loop step, zero-padded at the end
    comp_time: np.ndarray

    @property
    def steps(self) -> int:
        return int(self.N.size)

    def column(self, name: str) -> np.ndarray:
        """One column of the per-step result matrix, by name."""
        index = RESULT_FIELDS.index(name)
        return self.results[:, index]

    def last_result(self) -> Results:
        return Results.from_array(self.results[-1])


def load_experiment(path) -> ExperimentData:
    """Load ``exp60Data_test_neural.mat`` / ``exp61Data_test_neural.mat``."""
    path = Path(path)
    if path.suffix != ".mat":
        path = path.with_suffix(".mat")
    raw = loadmat(path)
    for key in ("Gf", "N", "t"):
        if key not in raw:
            raise KeyError(f"{path.name} has no variable {key!r}")
    return ExperimentData(
        name=path.stem.replace("Data_test_neural", ""),
        t=np.asarray(raw["t"], dtype=float).ravel(),
        fuel_flow=np.asarray(raw["Gf"], dtype=float).ravel(),
        rpm=np.asarray(raw["N"], dtype=float).ravel(),
    )


def simulate_open_loop(
    engine: SR30Engine,
    fuel_flow,
    delta_t: float,
    *,
    dt: float | None = None,
    initial_rpm: float | None = None,
    progress: bool = False,
) -> Simulation:
    """Drive ``engine`` with a fuel-flow record, one sample per call.

    Initialisation: the first call performs the steady-state solve *and* one
    dynamic step, then ``fuel_flow[0]`` is applied again on the first loop
    iteration.  ``rpm_plot`` therefore has index 0 as the
    state after the first loop step and the last entry stays zero).

    Set ``initial_rpm`` to start from a *known* shaft speed (typically the first
    measured point) instead.  The matching problem is then solved at that speed
    and no extra step is taken, so ``states[0]`` is the state at ``t = 0`` and
    ``rpm_plot`` simply equals ``N`` (no padding).  This exists to separate model error from initialisation error.
    """
    u = np.asarray(fuel_flow, dtype=float).ravel()
    n_samples = u.size
    if n_samples < 2:
        raise ValueError("need at least two fuel-flow samples")

    if initial_rpm is None:
        engine.reset()
        # counter == 0: steady state + one Euler step
        engine.step(u[0], delta_t)
    else:
        engine.initialize(u[0], initial_rpm)

    states = np.zeros((n_samples, 3))
    states[0] = (engine.N, engine.beta_c, engine.beta_t)

    results = np.zeros((n_samples - 1, len(RESULT_FIELDS)))
    comp_time = np.zeros(n_samples - 1)

    for sim in range(n_samples - 1):
        start = perf_counter()
        engine.last = None
        outcome = engine.step(u[sim], delta_t)
        comp_time[sim] = perf_counter() - start
        results[sim] = outcome.as_array()
        states[sim + 1] = (engine.N, engine.beta_c, engine.beta_t)
        if progress and (sim + 1) % 100 == 0:
            print(f"  step {sim + 1}/{n_samples - 1}  N={engine.N:,.0f} rpm")

    rpm_plot = np.zeros(n_samples)
    if initial_rpm is None:
        # rpm_plot[k] is the state after loop iteration k, so the
        # first entry is skipped and the last one never gets written (stays 0).
        rpm_plot[: n_samples - 1] = states[1:, 0]
    else:
        rpm_plot[:] = states[:, 0]

    if dt is None:
        dt = delta_t
    t = np.arange(n_samples, dtype=float) * dt

    return Simulation(
        t=t,
        fuel_flow=u,
        N=states[:, 0],
        beta_c=states[:, 1],
        beta_t=states[:, 2],
        results=results,
        rpm_plot=rpm_plot,
        comp_time=comp_time,
    )


@dataclass
class ValidationMetrics:
    """Tracking metrics between measured and modelled shaft speed."""

    variant: str
    n: int
    rmse: float
    rmse_pct: float
    fit: float
    mean_error: float

    def __str__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"{self.variant:<8s} n={self.n:5d}  RMSE={self.rmse:9.2f} rpm  "
            f"({self.rmse_pct:6.3f} %)  FIT={self.fit:6.2f} %  "
            f"bias={self.mean_error:+8.2f} rpm"
        )


def validation_metrics(
    rpm_exp,
    rpm_model,
    *,
    variant: str = "raw",
) -> ValidationMetrics:
    """Compute RMSE / percentage RMSE / FIT.

    ``variant="raw"`` compares the signals as logged, including two artefacts: the zero-padded last entry of ``RPM_plot`` and the fact
    that the model value at index ``k`` is compared with the measurement at
    index ``k`` although it is one sampling period ahead.

    ``variant="aligned"`` drops the first sample (whose modelled value already
    contains one period of integration) and the padded last entry, then compares
    the remaining samples one to one.  This is the definition used in the
    validation report; for exp60 it lowers the RMSE from 1936.9 to 491.5 rpm.
    """
    exp = np.asarray(rpm_exp, dtype=float).ravel()
    model = np.asarray(rpm_model, dtype=float).ravel()

    if exp.size != model.size:
        raise ValueError(
            f"expected equal-length signals, got {exp.size} and {model.size}"
        )

    if variant == "raw":
        error = exp - model
        reference = exp
    elif variant == "aligned":
        error = exp[1:-1] - model[1:-1]
        reference = exp[1:-1]
    else:
        raise ValueError(f"unknown variant {variant!r}; use one of {METRIC_VARIANTS}")

    if error.size == 0:
        raise ValueError("no samples to compare")

    rmse = float(np.sqrt(np.mean(error**2)))
    rmse_pct = float(100.0 * np.sqrt(np.mean((error / reference) ** 2)))
    fit = float(
        100.0 * (1.0 - np.linalg.norm(error) / np.linalg.norm(reference - reference.mean()))
    )
    return ValidationMetrics(
        variant=variant,
        n=int(error.size),
        rmse=rmse,
        rmse_pct=rmse_pct,
        fit=fit,
        mean_error=float(np.mean(error)),
    )
