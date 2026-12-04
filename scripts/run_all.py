"""Run the whole pipeline of the paper, in order.

 1. idle line u_min(h)                              -> models/idle_table.json
 2. offline phase at h0 (Alg. 1, Alg. 2, DAgger)    -> models/nominal
 3. commissioning calibration of the thresholds     -> models/thresholds.json
 4. health ramp h0 -> h_max, 12000 samples: proposed rules, fixed controller,
    buffer-triggered policy, controller retrained from scratch
 5. stress test (side thread cycling back to back, 2000 samples)
 6. constant-health adaptation at the 7 conditions  -> models/adapted_<level>
 7. alpha vs degradation
 8. closed-loop comparison, 7 conditions x 5 seeds x 6 methods
 9. open-loop step responses of the engine
10. tables, numbers.json, Figs. 9 and 10

    python scripts/run_all.py                 # everything (PB-MPC dominates the run time)
    python scripts/run_all.py --skip-pb       # without PB-MPC-D / PB-MPC-O in step 8
    python scripts/run_all.py --from-step 4   # reuse the shipped models of steps 1-3

Online runs are paced at Ts / time_scale (default 10x faster than real time).
"""

from __future__ import annotations

import argparse
import time

import make_ramp_figure
import make_tables
import open_loop_check
import run_alpha
import run_calibrate
import run_extended
import run_idle
import run_offline
import run_online

LEVELS = {"hd": "0.65,0.79", "moderate": "0.63,0.77", "severe": "0.62,0.76", "hmax": "0.61,0.75",
          "mild": "0.67,0.80", "comp_only": "0.65,0.81", "turb_only": "0.68,0.79"}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--skip-pb", action="store_true", help="omit PB-MPC in the closed-loop comparison")
    p.add_argument("--time-scale", type=float, default=10.0)
    p.add_argument("--from-step", type=int, default=1, choices=range(1, 11))
    a = p.parse_args(argv)
    T = ["--time-scale", str(a.time_scale)]
    ramp = T + ["--h-to", "hmax", "--ramp", "12000", "--steps", "12000"]
    steps = {
        1: lambda: run_idle.main([]),
        2: lambda: run_offline.main([]),
        3: lambda: run_calibrate.main([]),
        4: lambda: [run_online.main(ramp + ["--no-export", "--tag", "ramp_revised"]),
                    run_online.main(ramp + ["--no-side", "--tag", "ramp_static"]),
                    run_online.main(ramp + ["--policy", "buffer", "--no-export", "--tag", "ramp_paper"]),
                    run_online.main(ramp + ["--aug-per-check", "0", "--replay-size", "0", "--no-export",
                                            "--tag", "ramp_revised_noaug"])],
        5: lambda: run_online.main(T + ["--policy", "buffer", "--stress", "--steps", "2000", "--no-export",
                                        "--tag", "paper_stress"]),
        6: lambda: [run_online.main(T + ["--h-to", h, "--steps", "5000", "--export-to", f"adapted_{lv}",
                                         "--tag", f"const_{lv}"]) for lv, h in LEVELS.items()],
        7: lambda: run_alpha.main([]),
        8: lambda: run_extended.main(["--methods", "NN-MPC-D", "NN-MPC-O", "DD-MPC-D", "DD-MPC-O"]
                                     if a.skip_pb else []),
        9: lambda: open_loop_check.main([]),
        10: lambda: [make_tables.main([]), make_ramp_figure.main([])],
    }
    t0 = time.perf_counter()
    for k in range(a.from_step, 11):
        print(f"\n=== step {k} ({(time.perf_counter() - t0) / 60:.1f} min)", flush=True)
        steps[k]()
    print(f"run_all finished in {(time.perf_counter() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
