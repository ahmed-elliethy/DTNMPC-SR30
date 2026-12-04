#!/usr/bin/env python3
"""Validate the SR-30 model against the two experimental engine runs (exp60, exp61).

Typical use::

    python run_validation.py                  # both datasets, tables only
    python run_validation.py --plots          # also write PNG figures

The measured fuel flow of each run is applied open loop to the model and the
simulated shaft speed is compared with the measured one.  Two sets of metrics
are reported:

``raw``
    The signals as logged.  It includes the zero-padded last entry of the
    simulated speed and compares the model state of step ``k`` (one sampling
    period ahead) with measurement ``k``.

``aligned``
    The same signals after dropping the first sample and the padded tail, which
    is the fair one-to-one comparison.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from sr30 import SR30Engine, load_experiment, simulate_open_loop, validation_metrics
from sr30.experiment import METRIC_VARIANTS

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"

DEFAULT_DATASETS = (
    DATA_DIR / "exp60Data_test_neural.mat",
    DATA_DIR / "exp61Data_test_neural.mat",
)


def run_dataset(path: Path, *, delta_t: float, plots: bool, outdir: Path) -> dict:
    exp = load_experiment(path)
    engine = SR30Engine()
    started = time.perf_counter()
    sim = simulate_open_loop(engine, exp.fuel_flow, delta_t)
    elapsed = time.perf_counter() - started

    metrics = {v: validation_metrics(exp.rpm, sim.rpm_plot, variant=v) for v in METRIC_VARIANTS}

    print(f"\n{exp.name}: {len(exp)} samples, Ts = {delta_t:g} s, "
          f"{sim.steps} model steps")
    print(f"  wall clock {elapsed:.2f} s  ({1e3 * elapsed / sim.steps:.2f} ms/step)")
    for variant in METRIC_VARIANTS:
        print("  " + str(metrics[variant]))
    print(
        "  T3 range [{:.0f}, {:.0f}] K   beta_c [{:.3f}, {:.3f}]   "
        "beta_t [{:.3f}, {:.3f}]   max Newton iterations {:.0f}".format(
            sim.column("T3_o").min(),
            sim.column("T3_o").max(),
            sim.beta_c.min(),
            sim.beta_c.max(),
            sim.beta_t.min(),
            sim.beta_t.max(),
            sim.column("No_iteration").max(),
        )
    )

    summary = {
        "dataset": exp.name,
        "samples": len(exp),
        "steps": sim.steps,
        "delta_t": delta_t,
        "wall_time_s": elapsed,
        "metrics": {
            variant: metrics[variant].__dict__ for variant in METRIC_VARIANTS
        },
        "ranges": {
            "T3_o": [float(sim.column("T3_o").min()), float(sim.column("T3_o").max())],
            "beta_c": [float(sim.beta_c.min()), float(sim.beta_c.max())],
            "beta_t": [float(sim.beta_t.min()), float(sim.beta_t.max())],
            "max_iterations": float(sim.column("No_iteration").max()),
        },
    }

    if plots:
        import matplotlib

        matplotlib.use("Agg")  # headless: figures are only written to disk
        from sr30.plotting import plot_validation

        paths = plot_validation(sim, exp, outdir=outdir)
        print("  figures: " + ", ".join(str(p.name) for p in paths.values()))
        summary["figures"] = [str(p) for p in paths.values()]

    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("datasets", nargs="*", type=Path, help=".mat files to validate")
    parser.add_argument("--delta-t", type=float, default=0.436, help="sampling period (s)")
    parser.add_argument("--plots", action="store_true", help="write the figures to PNG")
    parser.add_argument("--outdir", type=Path, default=HERE / "figures",
                        help="figure directory (default: ./figures)")
    parser.add_argument("--json", type=Path, help="also write the summary as JSON")
    args = parser.parse_args(argv)

    datasets = [Path(p) for p in args.datasets] or list(DEFAULT_DATASETS)
    missing = [p for p in datasets if not p.exists()]
    if missing:
        for path in missing:
            print(f"error: missing dataset {path}", file=sys.stderr)
        return 2

    summaries = [
        run_dataset(
            path,
            delta_t=args.delta_t,
            plots=args.plots,
            outdir=args.outdir,
        )
        for path in datasets
    ]

    if args.json:
        args.json.write_text(json.dumps(summaries, indent=2) + "\n")
        print(f"\nsummary written to {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
