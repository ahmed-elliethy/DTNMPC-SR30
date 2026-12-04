"""Closed-loop comparison of the six methods (Tables 3, 4, 9-11; Figs. 5, 6).

For each fixed health condition the plant is f(.,.;h), the idle line u_min(h)
is applied at the actuator for every method, and the five test references
(seeds 4, 11, 12, 13, 14) have six segments of 50-100 samples.  "-D" methods
use the models adapted online at that condition (``models/adapted_<level>/``,
produced by run_online.py), "-O" methods the nominal models.  The first seed
of each method is plotted (Figs. 5-6 for ``hd``).

    python scripts/run_extended.py                          # all 7 conditions (PB-MPC is slow)
    python scripts/run_extended.py --levels hd --seeds 4 --methods NN-MPC-D NN-MPC-O
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from _common import add_common_args, hardware_info, load_net, settings_from, write_json

from dtnmpc.cem import CEMSolver
from dtnmpc.config import Health
from dtnmpc.controllers import CEMController, ClosedLoopResult, NNController, PBController, run_closed_loop
from dtnmpc.pbmpc import PhysicsMPC
from dtnmpc.plant import PhysicsPlant
from dtnmpc.plots import closed_loop_figure
from dtnmpc.reference import test_reference
from dtnmpc.tables import write_table

MAIN_LEVELS = {"hd": Health(0.65, 0.79), "moderate": Health(0.63, 0.77),
               "severe": Health(0.62, 0.76), "hmax": Health(0.61, 0.75)}
#: extra conditions: mild degradation and single-component degradation
EXTRA_LEVELS = {"mild": Health(0.67, 0.80), "comp_only": Health(0.65, 0.81),
                "turb_only": Health(0.68, 0.79)}
LEVELS = {**MAIN_LEVELS, **EXTRA_LEVELS}
ALL = ["NN-MPC-D", "NN-MPC-O", "DD-MPC-D", "DD-MPC-O", "PB-MPC-D", "PB-MPC-O"]


def make_controller(m, s, h, nom, ada, device):
    if m.startswith("NN"):
        return NNController(load_net((ada if m.endswith("D") else nom) / "controller.pt"), s)
    if m.startswith("DD"):
        return CEMController(load_net((ada if m.endswith("D") else nom) / "engine.pt"), s,
                             solver=CEMSolver(s, device=device, seed=1))
    return PBController(PhysicsMPC(s, h if m.endswith("D") else s.h0))


def main(argv=None):
    p = add_common_args(argparse.ArgumentParser(description=__doc__))
    p.add_argument("--levels", nargs="+", default=list(LEVELS), choices=list(LEVELS))
    p.add_argument("--methods", nargs="+", default=ALL, choices=ALL)
    p.add_argument("--seeds", nargs="+", type=int, default=None)
    p.add_argument("--reuse", action="store_true")
    args = p.parse_args(argv)
    s = settings_from(args)
    seeds = list(args.seeds or s.test_seeds)
    nom = Path(args.models) / "nominal"
    out = Path(args.results) / "extended"
    rows, raw = [], {}
    for lv in args.levels:
        h = LEVELS[lv]
        ada = Path(args.models) / f"adapted_{lv}"
        plant = PhysicsPlant(h, s.Ts)
        x0, _ = plant.initial_state(s.u_min_at(h))
        for m in args.methods:
            if m.endswith("D") and not m.startswith("PB") and not (ada / "controller.pt").exists():
                print(f"[{lv}] {m}: no adapted models in {ada}; skipped")
                continue
            errs, times, t3s, flames = [], [], [], 0
            for sd in seeds:
                log = out / lv / f"{m}_seed{sd}.npz"
                if args.reuse and log.exists():
                    d = np.load(log)
                    r = ClosedLoopResult(m, d["X"], d["U"], d["T3"], d["ref"], d["action_time"])
                    if int(d["flameout_step"]) >= 0:
                        r.extra["flameout_step"] = int(d["flameout_step"])
                else:
                    ref = test_reference(x0[0], s, seed=sd)
                    ctrl = make_controller(m, s, h, nom, ada, args.device)
                    try:
                        r = run_closed_loop(m, ctrl, s, h, ref, x0=x0)
                        if isinstance(ctrl, CEMController):
                            r.extra["infeasible_steps"] = ctrl.solver.n_infeasible
                        elif isinstance(ctrl, PBController):
                            r.extra["infeasible_steps"] = ctrl.mpc.n_infeasible
                        else:
                            r.extra["infeasible_steps"] = 0
                    finally:
                        if m.startswith("PB"):
                            ctrl.mpc.close()
                    log.parent.mkdir(parents=True, exist_ok=True)
                    r.save(log)
                    if sd == seeds[0]:
                        closed_loop_figure(r, s, Path(args.results) / "figures" / "extended" /
                                           f"{lv}_{m.lower().replace('-', '_')}",
                                           title=f"{m}, h = ({h.eta_c}, {h.eta_t}), seed {sd}")
                summ = r.summary()
                raw[(lv, m, sd)] = summ
                if summ["flameout"]:
                    flames += 1
                else:
                    errs.append(summ["mean_rpm_error"])
                times.append(summ["mean_action_time_s"])
                t3s.append(summ["max_T3_K"])
                print(f"[{lv}] {m:9s} seed {sd:3d}: err {summ['mean_rpm_error']:7.0f} rpm"
                      f"  t {1e3 * summ['mean_action_time_s']:8.3f} ms  maxT3 {summ['max_T3_K']:6.0f} K"
                      + ("  FLAME-OUT" if summ["flameout"] else ""), flush=True)
            rows.append({"level": lv, "method": m, "eta_c": h.eta_c, "eta_t": h.eta_t,
                         "u_min": s.u_min_at(h), "n_seeds": len(seeds), "flameouts": flames,
                         "err_mean": float(np.mean(errs)) if errs else float("nan"),
                         "err_std": float(np.std(errs, ddof=1)) if len(errs) > 1 else float("nan"),
                         "time_ms": 1e3 * float(np.mean(times)), "max_T3": float(np.max(t3s))})
    # gains NN-D vs NN-O per level (paired by seed)
    gains = []
    for lv in args.levels:
        pairs = [(raw[(lv, "NN-MPC-D", sd)], raw[(lv, "NN-MPC-O", sd)]) for sd in seeds
                 if (lv, "NN-MPC-D", sd) in raw and (lv, "NN-MPC-O", sd) in raw]
        if not pairs:
            continue
        g = [100 * (o["mean_rpm_error"] - d["mean_rpm_error"]) / o["mean_rpm_error"]
             for d, o in pairs if not (d["flameout"] or o["flameout"])]
        gains.append({"level": lv, "gain_mean_pct": float(np.mean(g)) if g else float("nan"),
                      "gain_min_pct": float(np.min(g)) if g else float("nan"),
                      "seeds_no_gain": int(sum(x <= 0 for x in g)),
                      "flameouts_D": int(sum(d["flameout"] for d, _ in pairs)),
                      "flameouts_O": int(sum(o["flameout"] for _, o in pairs))})
    for r in rows:
        r["err"] = (f"{r['err_mean']:.0f} $\\pm$ {r['err_std']:.0f}" if np.isfinite(r["err_std"])
                    else f"{r['err_mean']:.0f}")
    write_json(out / "summary.json", {"rows": rows, "gains": gains, "seeds": seeds,
                                      "hardware": hardware_info(), "settings": s.to_dict()})
    tdir = Path(args.results) / "tables" / "extended_runs"
    write_table(rows, [("level", "Level", ""), ("method", "Method", ""), ("err", "Mean RPM error", ""),
                       ("flameouts", "Flame-outs", "d"), ("time_ms", "Action time [ms]", ".3g"),
                       ("max_T3", "Max T03 [K]", ".0f")], tdir / "extended_runs", label="tab:extended_runs",
                caption=f"Mean RPM error (mean $\\pm$ std over seeds {seeds}) per degradation level.")
    if gains:
        write_table(gains, [("level", "Level", ""), ("gain_mean_pct", "Gain NN-D vs NN-O [%]", ".1f"),
                            ("gain_min_pct", "Worst seed [%]", ".1f"),
                            ("seeds_no_gain", "Seeds without gain", "d"),
                            ("flameouts_D", "Flame-outs D", "d"), ("flameouts_O", "Flame-outs O", "d")],
                    tdir / "extended_runs_gain", label="tab:extended_runs_gain",
                    caption="Adaptation gain of NN-MPC-D over NN-MPC-O, paired by seed.")
    for g in gains:
        print(f"[{g['level']}] NN-MPC-D vs NN-MPC-O: {g['gain_mean_pct']:+.1f} % (worst {g['gain_min_pct']:+.1f} %),"
              f" no gain on {g['seeds_no_gain']} seeds, flame-outs D/O {g['flameouts_D']}/{g['flameouts_O']}")


if __name__ == "__main__":
    main()
