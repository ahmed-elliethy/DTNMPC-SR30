"""Idle line (minimum sustainable fuel flow) along h0 -> h_max.

Beyond h_d the engine cannot hold the nominal idle fuel 0.0017 kg/s: the
matching iteration diverges (flame-out / run-down).  The idle schedule is the
smallest fuel flow from which the engine starts, accelerates to u_max and
decelerates back without diverging, plus a 3 % margin, made monotone.  It plays
the role of the fuel-control unit's minimum-flow stop and is applied at the
actuator for every method.

    python scripts/run_idle.py            # -> models/idle_table.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from _common import add_common_args, settings_from

from dtnmpc.plant import idle_table


def main(argv=None):
    p = add_common_args(argparse.ArgumentParser(description=__doc__))
    p.add_argument("--margin", type=float, default=0.03)
    args = p.parse_args(argv)
    s = settings_from(args)
    tb = idle_table(s.h0, s.h_max, margin=args.margin, Ts=s.Ts, u_min=s.u_min, u_max=s.u_max)
    out = Path(args.models) / "idle_table.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"h0": s.h0.__dict__, "h_max": s.h_max.__dict__,
                               "margin": args.margin, "table": tb}, indent=1))
    for g, u in tb:
        h = s.h0.lerp(s.h_max, g)
        print(f"  level {g:.1f}  h=({h.eta_c:.3f},{h.eta_t:.3f})  u_min={u:.6f} kg/s")
    print(f"written {out}")


if __name__ == "__main__":
    main()
