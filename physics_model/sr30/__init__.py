"""Component-level physics-based model of the SR-30 turbojet engine.

Small Python API::

    from sr30 import SR30Engine, load_experiment, simulate_open_loop

    engine = SR30Engine()                     # eta_c=0.665, eta_t=0.77
    exp = load_experiment("data/exp60Data_test_neural.mat")
    sim = simulate_open_loop(engine, exp.fuel_flow, delta_t=0.436)
    print(sim.column("T3_o").max())           # turbine inlet temperature
"""

from __future__ import annotations

from .atmosphere import standard_atmosphere
from .config import AmbientState, EngineConfig
from .cp import cp_air, cp_gas
from .design_point import DesignPoint, design_point_calculation
from .engine import (
    DesignData,
    SR30Engine,
    build_design_data,
    physics_based_model_realtime,
    reset_default_engine,
)
from .experiment import (
    ExperimentData,
    Simulation,
    load_experiment,
    simulate_open_loop,
    validation_metrics,
)
from .maps import ScaledMaps, build_scaled_maps
from .matching import CyclePoint, evaluate_cycle
from .newton import newton_raphson_gf_demand, newton_raphson_gf_demand_tr
from .results import RESULT_INDEX, Results

__version__ = "1.0.0"

__all__ = [
    "AmbientState",
    "EngineConfig",
    "DesignData",
    "DesignPoint",
    "CyclePoint",
    "ExperimentData",
    "Results",
    "RESULT_INDEX",
    "SR30Engine",
    "ScaledMaps",
    "Simulation",
    "build_design_data",
    "build_scaled_maps",
    "cp_air",
    "cp_gas",
    "design_point_calculation",
    "evaluate_cycle",
    "load_experiment",
    "newton_raphson_gf_demand",
    "newton_raphson_gf_demand_tr",
    "physics_based_model_realtime",
    "reset_default_engine",
    "simulate_open_loop",
    "standard_atmosphere",
    "validation_metrics",
]
