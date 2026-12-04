"""Commissioning calibration of the adaptation thresholds (Section 4.2, Fig. 7).

The nominal models run on the *nominal* plant with the side thread in observe
mode: every K steps it computes alpha (from the measurable outputs N, T03) and
eps_k (relative gap between the surrogate and CEM-MPC on the current model),
without adapting.  The thresholds are then

    T_alpha = mean(alpha) + 3 std(alpha)           (noise floor of the healthy engine)
    collect    = T_alpha
    refine now = 4 T_alpha
    suspend    = alpha_env: error of the nominal model at the edge of the certified
                 envelope h_max (offline, 5 seeds x 400 samples, with the idle line),
                 i.e. "the current model is wrong by more than the whole certified
                 degradation span" -> flag for maintenance
    eps        = mean(eps_k) + 3 std(eps_k)

and are written to ``models/thresholds.json``.  They are fixed before any
degraded run, so no test result can influence them.

    python scripts/run_calibrate.py --steps 8000 --time-scale 20
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from _common import add_common_args, load_net, settings_from, write_json

import run_online
from dtnmpc.adaptation import alpha_error
from dtnmpc.datagen import engine_dataset
from dtnmpc.plots import C, INK2, save

import matplotlib.pyplot as plt


def main(argv=None):
    p = add_common_args(argparse.ArgumentParser(description=__doc__))
    p.add_argument("--steps", type=int, default=8000)
    p.add_argument("--time-scale", type=float, default=20.0)
    p.add_argument("--k-sigma", type=float, default=3.0)
    p.add_argument("--ref-seed", type=int, default=201)
    p.add_argument("--reuse-run", action="store_true", help="reuse the logged commissioning run")
    args = p.parse_args(argv)
    tag = "calibration"
    if not (args.reuse_run and (Path(args.results) / "online" / tag / "events.json").exists()):
        run_online.main(["--observe", "--h-to", "h0", "--steps", str(args.steps),
                         "--time-scale", str(args.time_scale), "--no-export", "--tag", tag,
                         "--ref-seed", str(args.ref_seed), "--models", args.models,
                         "--results", args.results])
    ev = json.loads((Path(args.results) / "online" / tag / "events.json").read_text())
    alpha = np.array([e["alpha"] for e in ev if e["kind"] == "alpha"])
    eps = np.array([e["eps_k"] for e in ev if e["kind"] == "eps" and np.isfinite(e["eps_k"])])
    k = args.k_sigma
    t_a = float(alpha.mean() + k * alpha.std(ddof=1))
    t_e = float(eps.mean() + k * eps.std(ddof=1))
    # ---- envelope anchor for the suspend band ------------------------------------
    s = settings_from(args)
    f = load_net(Path(args.models) / "nominal" / "engine.pt")
    um = s.u_min_at(s.h_max)
    env = [alpha_error(f, *engine_dataset(s.with_(u_min=um), s.h_max, 400, seed=sd), (0, 3))[0]
           for sd in range(4, 9)]
    a_env = float(np.mean(env))
    out = {"alpha_keep": t_a, "alpha_refine_now": 4 * t_a, "alpha_suspend": a_env,
           "alpha_env_values": env, "h_max": s.h_max.__dict__,
           "eps_pct": t_e, "alpha_outputs": [0, 3], "k_sigma": k,
           "alpha_mean": float(alpha.mean()), "alpha_std": float(alpha.std(ddof=1)),
           "eps_mean": float(eps.mean()), "eps_std": float(eps.std(ddof=1)),
           "n_windows": int(len(alpha)), "window": 400, "steps": args.steps,
           "ref_seed": args.ref_seed, "alpha_values": alpha.tolist(), "eps_values": eps.tolist()}
    write_json(Path(args.models) / "thresholds.json", out)
    print(f"alpha (N,T03): mean {alpha.mean():.3f} %, std {alpha.std(ddof=1):.3f} %  ->  "
          f"collect {t_a:.3f} %, refine now {4 * t_a:.3f} %, suspend (envelope) {a_env:.2f} %")
    print(f"eps_k:         mean {eps.mean():.2f} %, std {eps.std(ddof=1):.2f} %  ->  eps = {t_e:.2f} %")

    fig, ax = plt.subplots(1, 2, figsize=(8.4, 3.2))
    for a, v, thr, lab in ((ax[0], alpha, t_a, "alpha (N, T03) [%]"), (ax[1], eps, t_e, "eps_k [%]")):
        a.hist(v, bins=12, color=C[0], edgecolor="white", linewidth=1.5)
        a.axvline(thr, color=INK2, ls="--", lw=1.0)
        a.annotate("mean + 3 std", (thr, 1.0), xycoords=("data", "axes fraction"), ha="left",
                   va="top", color=INK2, fontsize=8)
        a.set_xlabel(lab); a.set_ylabel("Windows (K = 400)")
    save(fig, Path(args.results) / "figures" / "fig_calibration")


if __name__ == "__main__":
    main()
