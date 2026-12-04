"""Offline phase at the nominal health h0 (Algorithms 1 and 2, Section 4.1).

Algorithm 1 trains the data-driven engine model f_hat (4-6-4) on physics-model
data; Algorithm 2 generates CEM-MPC targets with f_hat and trains the
controller pi (9-20-20-1), followed by DAgger rounds on f_hat.

    python scripts/run_offline.py            # -> models/nominal/
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from _common import add_common_args, hardware_info, settings_from, write_json

from dtnmpc.cem import CEMSolver
from dtnmpc.datagen import controller_dataset, dagger_labels, engine_dataset
from dtnmpc.plant import PhysicsPlant
from dtnmpc.reference import episode_reference
from dtnmpc.nets import controller, engine_model
from dtnmpc.train import fit


def main(argv=None):
    p = add_common_args(argparse.ArgumentParser(description=__doc__))
    p.add_argument("--tag", default="nominal", help="output sub-folder of --models")
    p.add_argument("--episodes", type=int, default=None, help="Alg. 2 episodes (default 10)")
    p.add_argument("--engine-samples", type=int, default=None)
    p.add_argument("--seed", type=int, default=4)
    args = p.parse_args(argv)
    s = settings_from(args)
    h = s.h0
    out = Path(args.models) / args.tag
    out.mkdir(parents=True, exist_ok=True)
    print(f"Offline phase at h = {h}  ->  {out}")

    # ---------------- Algorithm 1: data-driven engine model ---------------------
    t0 = time.perf_counter()
    X, Y = engine_dataset(s, h, args.engine_samples, seed=args.seed)
    f = engine_model(s.engine_hidden, seed=args.seed)
    rep_e = fit(f, X, Y, epochs=10000, max_fail=20, min_grad=0.0, seed=args.seed)
    f.save(out / "engine.pt")
    np.savez(out / "engine_data.npz", X=X, Y=Y)
    print(f"[Alg.1] {len(X)} samples, engine model {rep_e.as_dict()}  ({time.perf_counter() - t0:.1f} s)")

    # ---------------- Algorithm 2: MPC targets + controller ---------------------
    t1 = time.perf_counter()
    solver = CEMSolver(s, device=args.device, seed=1)
    d = controller_dataset(s, f, h, n_episodes=args.episodes, solver=solver)
    def new_ctrl():
        return controller(s.n_ctrl_inputs, s.controller_hidden, seed=args.seed,
                          n_hidden2=s.controller_hidden2)

    long_fit = dict(epochs=3000, max_fail=20)
    pi = new_ctrl()
    rep_c = fit(pi, d["inputs"], d["targets"], seed=args.seed, **long_fit)
    # ---- DAgger on the data-driven model: label the states the controller visits
    Cagg, Lagg = d["inputs"], d["targets"]
    dagger_log = []
    x_init, _ = PhysicsPlant(h, s.Ts).initial_state(s.u_min)
    rng = np.random.default_rng(args.seed)
    for it in range(s.offline_dagger_rounds):
        td = time.perf_counter()
        E = args.episodes or s.n_episodes
        refs = np.stack([episode_reference(100 + 10 * it + e, x_init[0], s) for e in range(E)])
        X0 = np.repeat(x_init[None], E, 0); U0 = np.full(E, s.u_min)
        Cn, Ln = dagger_labels(pi, f, s, solver, X0, U0, refs, beta=0.5 * 0.5 ** it, rng=rng)
        Cagg, Lagg = np.concatenate([Cagg, Cn]), np.concatenate([Lagg, Ln])
        pi = new_ctrl()
        rep_c = fit(pi, Cagg, Lagg, seed=args.seed, **long_fit)
        dagger_log.append({"round": it + 1, "new_labels": int(len(Ln)), "total": int(len(Lagg)),
                           "seconds": time.perf_counter() - td, **rep_c.as_dict()})
        print(f"[DAgger {it + 1}] +{len(Ln)} labels -> {len(Lagg)}, controller {rep_c.as_dict()}", flush=True)
    d["inputs"], d["targets"] = Cagg, Lagg
    pi.save(out / "controller.pt")
    np.savez(out / "controller_data.npz", **{k: v for k, v in d.items() if isinstance(v, np.ndarray)})
    rmse = float(np.sqrt(np.mean((pi.predict(d["inputs"])[:, 0] - d["targets"]) ** 2)))
    print(f"[Alg.2] {len(d['targets'])} targets in {d['elapsed']:.0f} s, "
          f"effective CEM time/MPC {d['gpu_time'].sum() / len(d['targets']):.5f} s, "
          f"max plant T3 {np.nanmax(d['T3']):.1f} K, controller {rep_c.as_dict()}, RMSE {rmse:.3e}")

    write_json(out / "offline_report.json", {
        "health": h.__dict__, "settings": s.to_dict(), "hardware": hardware_info(),
        "engine": {"samples": len(X), **rep_e.as_dict()},
        "controller": {"samples": len(d["targets"]), "rmse": rmse, **rep_c.as_dict(),
                       "architecture": [s.n_ctrl_inputs, s.controller_hidden, s.controller_hidden2, 1],
                       "dagger": dagger_log,
                       "generation_s": d["elapsed"], "cem_infeasible": d["n_infeasible"],
                       "max_plant_T3": float(np.nanmax(d["T3"])),
                       "mean_rpm_error_episodes": float(np.mean(np.abs(
                           d["X"][:, 1:, 0] - d["refs"][:, :d["X"].shape[1] - 1])))},
        "total_s": time.perf_counter() - t0,
    })


if __name__ == "__main__":
    main()
