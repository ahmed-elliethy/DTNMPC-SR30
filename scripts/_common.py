"""Shared helpers for the experiment scripts."""

from __future__ import annotations

import json
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dtnmpc._paths import MODELS_ROOT, RESULTS_ROOT  # noqa: E402
from dtnmpc.config import AdaptationSettings, CEMSettings, Settings  # noqa: E402
from dtnmpc.nets import FFNN  # noqa: E402


def add_common_args(p):
    p.add_argument("--population", type=int, default=None, help="CEM population override")
    p.add_argument("--device", default=None, help="torch device for CEM (default: cuda if available)")
    p.add_argument("--models", default=str(MODELS_ROOT), help="model folder")
    p.add_argument("--results", default=str(RESULTS_ROOT), help="results folder")
    return p


def settings_from(args, **adapt_kw) -> Settings:
    """Paper settings, completed with the idle line and the calibrated thresholds
    stored in the model folder (``idle_table.json``, ``thresholds.json``)."""
    s = Settings()
    if getattr(args, "population", None):
        s = s.with_(cem=CEMSettings(**{**s.cem.__dict__, "population": args.population}))
    s = with_model_files(s, Path(args.models))
    if adapt_kw:
        s = s.with_(adapt=AdaptationSettings(**{**s.adapt.__dict__, **adapt_kw}))
    return s


def with_model_files(s: Settings, models: Path) -> Settings:
    """Attach the health-dependent idle line and the calibrated adaptation thresholds."""
    idle = models / "idle_table.json"
    if idle.exists():
        s = s.with_(idle_table=tuple(tuple(p) for p in json.loads(idle.read_text())["table"]))
    else:
        print(f"WARNING: {idle} missing (run scripts/run_idle.py); constant u_min used")
    th = models / "thresholds.json"
    if th.exists():
        s = s.with_(adapt=AdaptationSettings(**{**s.adapt.__dict__, "thresholds_file": str(th)}))
    return s


def load_net(path) -> FFNN:
    return FFNN.load(path)


def write_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=1, default=float))


def hardware_info() -> dict:
    import os

    import torch

    info = {"python": sys.version.split()[0], "platform": platform.platform(),
            "cpu": platform.processor() or platform.machine(), "cpu_count": os.cpu_count(),
            "torch": torch.__version__, "cuda": torch.cuda.is_available()}
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    info["cpu"] = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
    return info
