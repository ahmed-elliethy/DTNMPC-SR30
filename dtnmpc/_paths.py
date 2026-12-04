"""Repository paths; puts the SR-30 physics model (``physics_model/sr30``) on ``sys.path``."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SR30_ROOT = PROJECT_ROOT / "physics_model"
RESULTS_ROOT = PROJECT_ROOT / "results"
MODELS_ROOT = PROJECT_ROOT / "models"

if str(SR30_ROOT) not in sys.path:
    sys.path.insert(0, str(SR30_ROOT))
