"""Online phase: dual-threaded run (Algorithm 3, Section 5.4).

Starts from the nominal models and runs the main thread on the (degrading)
physics plant while the side thread adapts.  Used for

* constant-health adaptation: the models active at the end become NN-MPC-D
  (controller) and DD-MPC-D (engine model) for that condition
      python scripts/run_online.py --time-scale 10 --h-to 0.65,0.79 --steps 5000 \
          --export-to adapted_hd --tag const_hd
* the health ramp h0 -> h_max (Tables 5-8, Figs. 9-10)
      python scripts/run_online.py --time-scale 10 --h-to hmax --ramp 12000 --steps 12000 \
          --no-export --tag ramp_revised                       # proposed rules
      ... --policy buffer --tag ramp_paper                     # buffer-triggered
      ... --no-side --tag ramp_static                          # fixed controller
      ... --aug-per-check 0 --replay-size 0 --tag ramp_revised_noaug   # from scratch
* the stress test (side thread cycling back to back)
      python scripts/run_online.py --time-scale 10 --policy buffer --stress --steps 2000 \
          --no-export --tag paper_stress
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from _common import add_common_args, hardware_info, load_net, settings_from, write_json

from dtnmpc.online import HealthProfile, run_online
from dtnmpc.plant import PhysicsPlant
from dtnmpc.plots import online_figure
from dtnmpc.config import Health
from dtnmpc.reference import paper_reference

#: command-line policy names -> internal names
POLICIES = {"proposed": "revised", "buffer": "paper"}


def training_reference(s, N0, n_steps, first_seed=101):
    """Concatenated random references (same rule as the test references, other seeds)."""
    parts, total, e = [], 0, first_seed
    while total < n_steps + s.Np + 1:
        r = paper_reference(e, N0, s)
        r = r[20:] if parts else r
        parts.append(r[: len(r) - s.Np - 1])
        total += len(parts[-1])
        e += 1
    ref = np.concatenate(parts)
    return np.concatenate([ref, np.full(s.Np + 1, ref[-1])])


def main(argv=None):
    p = add_common_args(argparse.ArgumentParser(description=__doc__))
    p.add_argument("--policy", choices=list(POLICIES), default="proposed",
                   help="proposed rules (default) or the buffer-triggered baseline")
    p.add_argument("--h-to", default="hd",
                   help="plant health at the end of the ramp: hd, hmax, h0 or 'ETA_C,ETA_T'")
    p.add_argument("--observe", action="store_true",
                   help="compute alpha/eps_k only, no adaptation (commissioning calibration)")
    p.add_argument("--export-to", default="adapted", help="model sub-folder for the final models")
    p.add_argument("--steps", type=int, default=5000)
    p.add_argument("--time-scale", type=float, default=1.0,
                   help="run faster than real time (period = Ts / time_scale)")
    p.add_argument("--ramp", type=int, default=0,
                   help="health ramp h0 -> h_to over this many steps (0 = constant h_to)")
    p.add_argument("--n-trig", type=int, default=None)
    p.add_argument("--n-d", type=int, default=None)
    p.add_argument("--val-eps", type=float, default=None, help="buffer-triggered: validation gate")
    p.add_argument("--eps", type=float, default=None, help="epsilon [%%] (default: calibrated)")
    p.add_argument("--check-every", type=int, default=None)
    p.add_argument("--aug-per-check", type=int, default=None, help="Rule 2: perturbed labels per check")
    p.add_argument("--replay-size", type=int, default=None, help="Rule 2: replay buffer (0 = labels since last replacement)")
    p.add_argument("--alpha-outputs", nargs="+", type=int, default=None,
                   help="outputs for alpha (0=N,1=bC,2=bT,3=T03; default 0 3)")
    p.add_argument("--no-side", action="store_true", help="side thread not running (timing reference)")
    p.add_argument("--stress", action="store_true", help="side thread cycles back-to-back")
    p.add_argument("--no-limiter", action="store_true")
    p.add_argument("--no-pin", action="store_true", help="do not pin main/side to disjoint cores")
    p.add_argument("--ref-seed", type=int, default=101)
    p.add_argument("--from", dest="src", default="nominal", help="initial model folder")
    p.add_argument("--tag", default=None)
    p.add_argument("--no-export", action="store_true", help="do not copy final models to models/adapted")
    args = p.parse_args(argv)
    kw = {k: v for k, v in dict(policy=POLICIES[args.policy], n_trig=args.n_trig, n_d=args.n_d,
                                 val_eps=args.val_eps, eps_pct=args.eps,
                                 check_every=args.check_every,
                                 aug_per_check=args.aug_per_check, replay_size=args.replay_size,
                                 alpha_outputs=tuple(args.alpha_outputs) if args.alpha_outputs else None,
                                 mode="observe" if args.observe else None).items() if v is not None}
    s = settings_from(args, **kw)
    src = Path(args.models) / args.src
    f, pi = load_net(src / "engine.pt"), load_net(src / "controller.pt")
    h_to = {"hd": s.hd, "hmax": s.h_max, "h0": s.h0}.get(args.h_to)
    if h_to is None:
        h_to = Health(*map(float, args.h_to.split(",")))
    prof = HealthProfile(s.h0, h_to, ramp_steps=args.ramp)
    x0, _ = PhysicsPlant(prof(0), s.Ts).initial_state(s.u_min_at(prof(0)))
    ref = training_reference(s, x0[0], args.steps, args.ref_seed)
    tag = args.tag or (f"{s.adapt.policy}" + ("_idle" if args.no_side else "") +
                       ("_stress" if args.stress else "") + (f"_ramp{args.ramp}" if args.ramp else ""))
    out = Path(args.results) / "online" / tag
    print(f"Dual-thread run '{tag}': {args.steps} steps, period {s.Ts / args.time_scale * 1e3:.1f} ms, "
          f"policy {s.adapt.policy}, side={'off' if args.no_side else 'on'}")
    res = run_online(s, f, pi, ref, health=prof, n_steps=args.steps, time_scale=args.time_scale,
                     side=not args.no_side, device=args.device, force_cycles=args.stress,
                     limiter=not args.no_limiter, pin_cores=not args.no_pin)
    res.meta.update({"hardware": hardware_info(), "ref_seed": args.ref_seed, "ramp": args.ramp,
                     "source_models": str(src), "h_to": h_to.__dict__,
                     "idle_table": s.idle_table})
    res.save(out)
    online_figure(res, s, Path(args.results) / "figures" / f"online_{tag}")
    summ = res.summary()
    for k, v in summ.items():
        print(f"  {k:32s} {v}")
    cycles = [p for k, p in res.events if k == "cycle_end"]
    for c in cycles:
        print(f"  cycle {c['cycle']} @ step {c['step']}: engine {c['t_engine']:.1f}s, "
              f"targets {c['t_targets']:.1f}s ({c['n_labels']}), ctrl {c['t_ctrl']:.1f}s, "
              f"val err {c['validation_error']:.4f} -> {'PROMOTED' if c['promoted'] else 'rejected'}")
    if not args.no_side and not args.no_export and res.final_ctrl is not None and summ["controller_replacements"] > 0:
        dst = Path(args.models) / args.export_to
        dst.mkdir(parents=True, exist_ok=True)
        res.final_engine.save(dst / "engine.pt")
        res.final_ctrl.save(dst / "controller.pt")
        write_json(dst / "provenance.json", {"run": str(out), **summ})
        print(f"  adapted models written to {dst}")
    elif not args.no_side and summ["controller_replacements"] == 0:
        print("  NOTE: no controller was promoted; models/adapted not updated")


if __name__ == "__main__":
    main()
