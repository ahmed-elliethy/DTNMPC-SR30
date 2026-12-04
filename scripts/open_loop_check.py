"""Open-loop step responses of the physics-based engine (Section 6, stability).

For several operating points between idle and maximum fuel, and for h0, h_1 and
h_max, the engine is brought to a steady state (fuel ramped at the rate limit from
idle, then held), a fuel step of +/-1e-4 kg/s is applied and held, and the shaft
speed response is recorded.  Reported per case: static gain dN/dWf, overshoot,
63 % time constant, 2 % settling time, and whether N converges monotonically.

    python scripts/open_loop_check.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from _common import MODELS_ROOT, RESULTS_ROOT, write_json

from dtnmpc.config import Health, Settings
from dtnmpc.plant import PhysicsPlant
from dtnmpc.tables import write_table

CASES = {"h0": Health(0.68, 0.81), "hd": Health(0.65, 0.79), "hmax": Health(0.61, 0.75)}


def response(plant, h, s, u0, du, n_settle=250, n_step=250):
    ulo = s.u_min_at(h)
    x, _ = plant.initial_state(ulo, h)
    u, k = ulo, 1
    while abs(u - u0) > 1e-12:                       # ramp at the rate limit
        u = min(u + s.du_max, u0) if u0 > u else max(u - s.du_max, u0)
        x, _ = plant.step(x, u, k, h); k += 1
    for _ in range(n_settle):
        x, _ = plant.step(x, u, k, h); k += 1
    N0 = x[0]
    N = []
    for _ in range(n_step):
        x, _ = plant.step(x, u0 + du, k, h); k += 1
        N.append(x[0])
    N = np.array(N)
    dN = N[-1] - N0
    rel = (N - N0) / dN if abs(dN) > 1e-9 else np.zeros_like(N)
    tau = int(np.argmax(rel >= 0.632)) + 1
    out_band = np.where(np.abs(rel - 1) > 0.02)[0]
    t_settle = int(out_band[-1] + 2) if len(out_band) else 1
    mono = bool(np.all(np.diff(N) * np.sign(dN) >= -1e-6 * abs(dN)))
    drift = abs(N[-1] - N[-21]) / max(abs(dN), 1e-9)       # change over the last 20 samples
    return {"u0": u0, "du": du, "N0": float(N0), "dN": float(dN), "gain": float(dN / du),
            "overshoot_pct": float(100 * max(0.0, rel.max() - 1)), "tau_samples": tau,
            "tau_s": tau * s.Ts, "settle_samples": t_settle, "settle_s": t_settle * s.Ts,
            "monotone": mono, "final_drift": float(drift)}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", default=str(RESULTS_ROOT))
    p.add_argument("--models", default=str(MODELS_ROOT))
    a = p.parse_args(argv)
    idle = json.loads((Path(a.models) / "idle_table.json").read_text())["table"]
    s = Settings(idle_table=tuple(map(tuple, idle)))
    rows = []
    for name, h in CASES.items():
        plant = PhysicsPlant(h, s.Ts)
        ulo = s.u_min_at(h)
        for u0 in np.linspace(ulo + 2e-4, s.u_max - 2e-4, 5):
            u0 = float(np.round(u0, 6))
            for du in (+1e-4, -1e-4):
                try:
                    r = response(plant, h, s, u0, du)
                except Exception as e:  # noqa: BLE001
                    r = {"u0": u0, "du": du, "error": str(e)}
                r["health"] = name
                rows.append(r)
                print(name, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()
                             if k in ("u0", "du", "N0", "gain", "overshoot_pct", "tau_s", "settle_s",
                                      "monotone", "final_drift", "error")}, flush=True)
    ok = [r for r in rows if "error" not in r]
    summary = {"cases": len(rows), "solved": len(ok), "all_monotone": all(r["monotone"] for r in ok),
               "all_positive_gain": all(r["gain"] > 0 for r in ok),
               "max_overshoot_pct": max(r["overshoot_pct"] for r in ok),
               "tau_s_range": [min(r["tau_s"] for r in ok), max(r["tau_s"] for r in ok)],
               "settle_s_range": [min(r["settle_s"] for r in ok), max(r["settle_s"] for r in ok)],
               "max_final_drift": max(r["final_drift"] for r in ok)}
    out = Path(a.results) / "open_loop"
    write_json(out / "open_loop.json", {"rows": rows, "summary": summary})
    write_table(ok, [("health", "Health", "s"), ("u0", "$W_f$ [kg/s]", ".5f"), ("du", "Step [kg/s]", ".0e"),
                     ("N0", "$N$ [rpm]", ".0f"), ("gain", "Gain [rpm/(kg/s)]", ".3g"),
                     ("overshoot_pct", "Overshoot [\\%]", ".2f"), ("tau_s", "$\\tau_{63}$ [s]", ".2f"),
                     ("settle_s", "2\\% settling [s]", ".2f")],
                Path(a.results) / "tables" / "open_loop", label="tab:open_loop",
                caption="Open-loop fuel-step responses of the physics-based engine.")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
