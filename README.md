# Dual-Threaded Neural Network Control of Gas Turbine Engines

Source code for the paper

> E. Mohamed, I. M. A. Ibrahem, A. Elliethy,
> **"Dual-Threaded Neural Network Control of Gas Turbine Engines: Real-Time MPC
> Surrogacy with Online Adaptation to Degradation."**

A feed-forward neural network is trained to imitate a model predictive
controller (MPC) of an SR-30 turbojet, so each control action costs one forward
pass instead of an online optimisation. To follow the engine as it degrades, the
controller runs in a **main thread** at the sampling rate. A **side thread**
monitors the mismatch between the data-driven engine model and the plant,
refines the model when needed, labels new states with MPC, and replaces the
controller between two sampling instants. Two rules drive the side thread:

* **Rule 1:** prediction error `alpha` with calibrated bands.
* **Rule 2:** controller–MPC discrepancy `eps_k`, checked every `K = 400` samples.

The repository contains:

| Folder | Content |
|---|---|
| [`physics_model/`](physics_model) | Component-level physics-based model of the SR-30 engine (the plant `f(x, u; h)`), its validation data and script. Stand-alone; see its [README](physics_model/README.md). |
| [`dtnmpc/`](dtnmpc) | The framework: data-driven engine model, neural controller, CEM-MPC (GPU), physics-based MPC (SLSQP), offline training, dual-threaded runtime and adaptation rules. |
| [`scripts/`](scripts) | One entry script per experiment, plus `run_all.py`, which reproduces the whole paper in order. |
| [`models/`](models) | The trained models used for the paper's results. |
| [`results/`](results) | The paper's tables (CSV + LaTeX), figures (PNG + PDF), and `numbers.json`, which lists every quoted number together with the log it comes from. |

## Installation

Python ≥ 3.10. We used Python 3.14 and PyTorch 2.15 with CUDA.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt     # numpy, scipy, matplotlib, torch
```

Install the PyTorch build that matches your CUDA version (see pytorch.org). A
CUDA GPU is used for the CEM and network training when available. All scripts
accept `--device cpu`, which is much slower for CEM.

## Quick start: evaluate the shipped models

Closed loop on the degraded engine `h1 = (0.65, 0.79)`, test trajectory seed 4:

```bash
python scripts/run_extended.py --levels hd --seeds 4 --methods NN-MPC-D NN-MPC-O DD-MPC-D
```

This prints the mean RPM error, the action time and the peak T03 of each method.
Logs go to `results/extended/hd/` and plots to `results/figures/extended/`.

Validate the physics model against the two measured engine runs:

```bash
cd physics_model && python run_validation.py --plots
```

## Reproducing the paper

```bash
./reproduce_paper.sh                 # = python scripts/run_all.py
./reproduce_paper.sh --from-step 4   # keep the shipped nominal models, idle line and thresholds
```

`run_all.py` runs these steps in order. Each step can also be run on its own
with the command shown; the defaults are the paper's settings.

| Step | Command | Produces |
|---|---|---|
| 1 | `python scripts/run_idle.py` | idle line `u_min(h)` along `h0 → h_max` → `models/idle_table.json` |
| 2 | `python scripts/run_offline.py` | offline phase at `h0` (Alg. 1, Alg. 2 + DAgger) → `models/nominal/` |
| 3 | `python scripts/run_calibrate.py` | commissioning run, calibrated `T_alpha`, `T_now`, `T_susp`, `epsilon` → `models/thresholds.json`, Fig. 7 |
| 4 | `python scripts/run_online.py --time-scale 10 --h-to hmax --ramp 12000 --steps 12000 --no-export --tag ramp_revised` | health ramp with the proposed rules; the same command with `--policy buffer --tag ramp_paper` gives the buffer-triggered baseline, with `--no-side --tag ramp_static` the fixed controller, and with `--aug-per-check 0 --replay-size 0 --tag ramp_revised_noaug` retraining from scratch |
| 5 | `python scripts/run_online.py --time-scale 10 --policy buffer --stress --steps 2000 --no-export --tag paper_stress` | stress test (side thread cycling back to back) |
| 6 | `python scripts/run_online.py --time-scale 10 --h-to 0.65,0.79 --steps 5000 --export-to adapted_hd --tag const_hd` | adapted models (NN-MPC-D, DD-MPC-D) per condition; repeated for all 7 conditions → `models/adapted_<level>/` |
| 7 | `python scripts/run_alpha.py` | `alpha` vs degradation, Fig. 8 |
| 8 | `python scripts/run_extended.py` | 7 conditions × 5 test trajectories × 6 methods, Figs. 5–6 |
| 9 | `python scripts/open_loop_check.py` | open-loop fuel-step responses of the engine (stability discussion, Sec. 6) |
| 10 | `python scripts/make_tables.py` and `python scripts/make_ramp_figure.py` | all tables, `numbers.json`, Figs. 9–10 |

On our machine (AMD Ryzen 7 5800H, NVIDIA GTX 1650), the full pipeline takes
roughly 3–4 hours, most of it PB-MPC in step 8. `--skip-pb` omits PB-MPC, but
step 10 needs the PB-MPC logs for Tables 3, 9, 10 and 11.

### Health conditions

| Name in the code | Paper | `(eta_C, eta_T)` |
|---|---|---|
| `h0` | nominal `h0` | (0.68, 0.81) |
| `hd` | `h1` | (0.65, 0.79) |
| `moderate` | `h2` | (0.63, 0.77) |
| `severe` | `h3` | (0.62, 0.76) |
| `hmax` | `h_max` | (0.61, 0.75) |
| `mild` | `h_m` | (0.67, 0.80) |
| `comp_only` | `h_C` | (0.65, 0.81) |
| `turb_only` | `h_T` | (0.68, 0.79) |

### Where each result comes from

| Paper | Output file in `results/` | Script (log it reads) |
|---|---|---|
| Table 3: comparison with MPC | `tables/main_results` | `run_extended.py` → `make_tables.py` |
| Table 4: ablation | `tables/ablation_results` | `run_extended.py` → `make_tables.py` |
| Fig. 5, Fig. 6: responses, seed 4 | `figures/fig_{pb,nn,dd}_mpc_{d,o}` | `run_extended.py` |
| Fig. 7: threshold calibration | `figures/fig_calibration` | `run_calibrate.py` |
| Fig. 8: `alpha` vs degradation | `figures/fig_alpha`, `tables/alpha` | `run_alpha.py` |
| Table 5: health ramp | `tables/ramp` | `run_online.py` (ramp runs) → `make_tables.py` |
| Fig. 9: ramp overview | `figures/fig_ramp_overview` | `make_ramp_figure.py` |
| Fig. 10, Table 6: controller switching | `figures/fig_switching`, `tables/switching` | `make_tables.py` |
| Table 7: main-thread action time | `tables/concurrent` | `run_online.py` (ramp + stress) → `make_tables.py` |
| Table 8: side-thread stage times | `tables/cycle_time` | `make_tables.py` |
| Table 9: all health conditions | `tables/extended`, `tables/extended_gain` (`h1`–`h_max`); `tables/extended_extra`, `tables/extended_gain_extra` (`h_m`, `h_C`, `h_T`) | `run_extended.py` → `make_tables.py` |
| Table 10: constraint satisfaction | `tables/constraints`, `tables/constraints_all` | `make_tables.py` |
| Table 11: operating limits | `tables/safety` | `make_tables.py` |
| Sec. 6: open-loop stability of the engine | `tables/open_loop` | `open_loop_check.py` |
| Every number quoted in the text | `numbers.json` | `make_tables.py` |

The shipped `extended*_extra` tables come from the original runs. A new run of
`make_tables.py` writes all seven conditions into `tables/extended` and
`tables/extended_gain` instead.

## Main settings

| Quantity | Value |
|---|---|
| Sampling period `Ts`; horizons `Np = Nc` | 0.436 s; 5 |
| Fuel flow `W_f`; rate limit | `[u_min(h), 0.0037]` kg/s; `|ΔW_f| ≤ 1e-4` kg/s per sample |
| Shaft speed; T03 limit | 40,000–80,000 rpm; 1100 K (data-driven MPC uses 1000 K: 100 K margin) |
| Engine model `f̂` | FFNN 4-6-4, `[u, N, β_C, β_T] → [N⁺, β_C⁺, β_T⁺, T03]`, Levenberg–Marquardt |
| Controller `π` | FFNN 9-20-20-1, `[u_{k-1}, x_k, r_k … r_{k+4}] → u_k`, + 2 offline DAgger rounds |
| CEM | population 16384, 3 iterations, 5 % elites, smoothing 0.7 |
| PB-MPC | SciPy SLSQP, ≤ 10 iterations, ≤ 30 function evaluations, parallel FD gradients |
| Adaptation | `K = 400`, `N_trig = 1000`, thresholds from `models/thresholds.json` |

All defaults are in [`dtnmpc/config.py`](dtnmpc/config.py). The idle line and
the calibrated thresholds are read from `models/`.

## Notes on reproducibility

* **Run-to-run variation.** The reference trajectories, data sets and network
  initialisations are seeded. GPU sampling in CEM, the concurrent timing of the
  two threads and the trigger instants of the side thread are not bit-for-bit
  reproducible, so retrained models and online runs give slightly different
  numbers. Closed-loop evaluation of a *given* model with NN-MPC is
  deterministic.
* **Accelerated real time.** The dual-thread runs are paced at
  `Ts / time_scale` (`--time-scale 10`, a period of 43.6 ms), as in the paper.
  Action times are measured on the main thread only; the main thread is pinned
  to one core and the side thread runs in a separate process (`--no-pin`
  disables pinning).
* **Timings depend on the hardware.** The speed-ups reported in the paper are
  ratios of mean action times measured with this implementation on the machine
  above.

## Citation

If you use this code, please cite the paper:

```bibtex
@article{mohamed_dual_threaded_nnmpc,
  title   = {Dual-Threaded Neural Network Control of Gas Turbine Engines:
             Real-Time MPC Surrogacy with Online Adaptation to Degradation},
  author  = {Mohamed, Eslam and Ibrahem, Ibrahem M. A. and Elliethy, Ahmed},
  journal = {(to appear)},
  year    = {2026}
}
```

## License

MIT; see [LICENSE](LICENSE).
