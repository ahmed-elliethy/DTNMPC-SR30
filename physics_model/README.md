# SR-30 physics-based engine model

A component-level, physics-based model of the SR-30 single-spool turbojet. It is
the high-fidelity plant `f(x, u; h)` used in the paper: in all closed-loop
experiments, for the physics-based MPC (PB-MPC), and to generate the training
data of the data-driven engine model.

* **State:** `x = [N, beta_C, beta_T]`, i.e. shaft speed and the compressor and turbine map
  coordinates.
* **Input:** `u = W_f`, the fuel flow [kg/s].
* **Health:** `h = (eta_C, eta_T)`, the compressor and turbine isentropic efficiencies.
* **Outputs:** a 28-column result vector, including the turbine inlet temperature `T3_o`
  (written T03 in the paper), pressures, power balance, thrust and SFC.

At every sampling period the model solves the component-matching problem with
a damped Newton–Raphson iteration on GasTurb-type compressor and turbine maps,
rescaled to the SR-30 design point. It then integrates the shaft dynamics over
one step.

This folder works on its own and only needs NumPy, SciPy and Matplotlib. The
controller code in [`../dtnmpc`](../dtnmpc) imports it through `dtnmpc/plant.py`.

## Install

Python 3.10 or newer.

```bash
python -m pip install -r requirements.txt
```

## Quick start

```python
from sr30 import SR30Engine, load_experiment, simulate_open_loop, validation_metrics

exp = load_experiment("data/exp60Data_test_neural.mat")   # t, Gf, N
sim = simulate_open_loop(SR30Engine(), exp.fuel_flow, delta_t=0.436)

print(validation_metrics(exp.rpm, sim.rpm_plot, variant="aligned"))

sim.column("T3_o")     # any of the 28 named result columns
sim.N, sim.beta_c, sim.beta_t
```

The engine object owns its state and advances one step at a time:

```python
engine = SR30Engine()          # eta_c = 0.665, eta_t = 0.77 (calibrated on exp60)
first = engine.step(0.0018)    # first call: steady-state solve + one step
second = engine.step(0.0018)
engine.N                       # shaft speed after the update
```

## Component health

The isentropic efficiencies are ordinary configuration fields:

```python
from sr30 import EngineConfig, SR30Engine, load_experiment, simulate_open_loop

exp = load_experiment("data/exp61Data_test_neural.mat")
for eta_c in (0.665, 0.65, 0.63):
    cfg = EngineConfig().with_health(eta_c=eta_c, eta_t=0.77)
    sim = simulate_open_loop(SR30Engine(cfg), exp.fuel_flow, delta_t=0.436)
    print(eta_c, sim.column("T3_o").max())
```

A lower efficiency lowers the speed reached at a given fuel flow and raises the
turbine inlet temperature. Far below the calibrated point, the matching problem
can become unsolvable at low fuel flow (flame-out or run-down). This is why the
controller experiments use a health-dependent idle line (see
`dtnmpc/plant.py::idle_table`).

The controller experiments in the paper use the nominal health
`h0 = (0.68, 0.81)` and degraded conditions down to `h_max = (0.61, 0.75)`.

## Validation against the engine data

`data/` holds two open-loop runs of the SR-30: the measured fuel flow and
shaft speed, sampled at `Ts = 0.436 s`. The model was calibrated on exp60;
exp61 is an independent validation run.

```bash
python run_validation.py                    # metrics for both runs
python run_validation.py --plots            # also writes figures/exp6*_*.png
```

| Dataset | Samples | raw RMSE | % | FIT | aligned RMSE | % | FIT |
|---|---|---|---|---|---|---|---|
| exp60 (calibration) | 1350 | 1936.88 rpm | 2.838 | 77.90 | 491.45 rpm | 0.805 | 94.39 |
| exp61 (validation) | 460 | 2480.34 rpm | 4.722 | 64.58 | 505.37 rpm | 0.746 | 92.75 |

* **raw** compares the signals as logged: the simulated speed is one sampling
  period ahead of the measurement, and the last sample is zero-padded.
* **aligned** drops the first sample and the padded tail, then compares the
  rest one to one. This is the fair comparison.

One model step takes about 3–6 ms on a laptop CPU.

## Layout

```text
physics_model/
├── sr30/
│   ├── config.py          engine constants and ambient state
│   ├── atmosphere.py      standard atmosphere (H in km)
│   ├── cp.py              piecewise-linear cp tables (NaN outside range)
│   ├── design_point.py    design-point calculation
│   ├── maps.py            compressor/turbine maps rescaled to the SR-30 design point
│   ├── matching.py        one cycle evaluation + finite-difference Jacobians
│   ├── newton.py          the Newton-Raphson matching solvers
│   ├── engine.py          SR30Engine (stateful) and a functional wrapper
│   ├── experiment.py      data loading, open-loop run, validation metrics
│   ├── plotting.py        validation figures
│   ├── results.py         the 28 named result columns
│   └── _tabledata.py      map and cp tables
├── data/                  exp60 / exp61 engine runs (.mat: t, Gf, N)
└── run_validation.py
```
