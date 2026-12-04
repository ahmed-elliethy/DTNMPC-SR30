"""alpha vs degradation (Section 5.4, Fig. 8).

For 11 health levels g = 0, 0.1, ..., 1 between h0 and h_max, the nominal engine
model is evaluated against the physics plant on fuel random walks that start on
the idle line (5 sets of 100 samples per level).  alpha is the max over the
measurable outputs (N, T03) of the mean percentage prediction error; the
crossings of the calibrated bands are written to ``results/alpha/crossings.json``.

    python scripts/run_alpha.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from _common import add_common_args, load_net, settings_from, write_json

from dtnmpc.adaptation import alpha_error
from dtnmpc.config import Health
from dtnmpc.datagen import engine_dataset
from dtnmpc.plots import alpha_figure
from dtnmpc.tables import write_table


def main(argv=None):
    p = add_common_args(argparse.ArgumentParser(description=__doc__))
    p.add_argument("--samples", type=int, default=100, help="samples per set")
    p.add_argument("--seeds", type=int, default=5, help="sample sets per level")
    p.add_argument("--h-max", nargs=2, type=float, default=None, metavar=("ETA_C", "ETA_T"))
    args = p.parse_args(argv)
    s = settings_from(args)
    f = load_net(Path(args.models) / "nominal" / "engine.pt")
    h_end = Health(*args.h_max) if args.h_max else s.h_max
    n_samp = args.samples
    seeds = list(range(4, 4 + args.seeds))
    levels = np.arange(0, 101, 10)
    rows = []
    for lv in levels:
        h = s.h0.lerp(h_end, lv / 100)
        sl = s.with_(u_min=s.u_min_at(h))          # start the random walk on the idle line
        A, AM, PER = [], [], []
        for sd in seeds:
            Z, Y = engine_dataset(sl, h, n_samp, seed=sd)
            a, per = alpha_error(f, Z, Y)
            am, _ = alpha_error(f, Z, Y, outputs=(0, 3))
            A.append(a); AM.append(am); PER.append(per)
        per = np.mean(PER, axis=0)
        a, am = float(np.mean(A)), float(np.mean(AM))
        rows.append({"level": int(lv), "eta_c": h.eta_c, "eta_t": h.eta_t, "u_min": sl.u_min,
                     "alpha": a, "alpha_std": float(np.std(A)), "alpha_meas": am,
                     "alpha_meas_std": float(np.std(AM)), "err_N": per[0], "err_bC": per[1],
                     "err_bT": per[2], "err_T3": per[3]})
        print(f"  {lv:3d} %  h=({h.eta_c:.4f},{h.eta_t:.4f})  alpha={a:7.2f} %  alpha_meas={am:6.2f} %"
              f"  per-output {np.round(per, 2)}")
    out = Path(args.results)
    tag = "alpha"
    write_json(out / "alpha" / f"{tag}.json", rows)
    write_table(rows, [("level", "Degradation [%]", "d"), ("alpha", "alpha [%]", ".2f"),
                       ("alpha_meas", "alpha (N,T03) [%]", ".2f"), ("err_N", "N [%]", ".2f"),
                       ("err_bC", "beta_C [%]", ".2f"), ("err_bT", "beta_T [%]", ".2f"),
                       ("err_T3", "T03 [%]", ".2f")],
                out / "tables" / tag, label=f"tab:{tag}", caption="Nominal engine-model error vs degradation.")
    th_file = Path(args.models) / "thresholds.json"
    if th_file.exists():
        import json

        th = json.loads(th_file.read_text())
        bands = (th["alpha_keep"], th["alpha_refine_now"], th["alpha_suspend"])
        cross = {}
        for name, b in zip(("collect", "refine_now", "suspend"), bands):
            hit = [r["level"] for r in rows if r["alpha_meas"] >= b]
            cross[name] = hit[0] if hit else None
            print(f"  alpha_meas crosses {name:10s} ({b:.3f} %) at {cross[name]} % degradation")
        write_json(out / "alpha" / "crossings.json", {"bands": bands, "crossing_level_pct": cross})
        alpha_figure(levels, [r["alpha_meas"] for r in rows], out / "figures" / "fig_alpha",
                     thresholds=bands, labels=("collect", "refine now", "suspend (envelope)"),
                     err=[r["alpha_meas_std"] for r in rows], ylabel="alpha from N, T03 [%]",
                     xlabel="Degradation [% of h0 -> h_max]")
    else:
        alpha_figure(levels, [r["alpha"] for r in rows], out / "figures" / "fig_alpha",
                     alpha_meas=[r["alpha_meas"] for r in rows])


if __name__ == "__main__":
    main()
