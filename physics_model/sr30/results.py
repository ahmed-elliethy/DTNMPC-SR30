"""The 28-element result vector returned by the engine model at every step.

This module names every column once so that no caller has to use magic
indices, while ``as_array()`` still returns the 28 values in a fixed order.
"""

from __future__ import annotations

from dataclasses import astuple, dataclass, fields

import numpy as np

__all__ = ["Results", "RESULT_FIELDS", "RESULT_INDEX"]

#: Names of the 28 columns, in order.
RESULT_FIELDS = (
    "P1_o",
    "P2_o",
    "P3_o",
    "P4_o",
    "P5_o",
    "P_5",
    "T1_o",
    "T2_o",
    "T3_o",
    "T4_o",
    "T_5",
    "reIN_c",
    "PRc",
    "EFF",
    "corr_m1",
    "reIN_T",
    "TPR",
    "TEFF",
    "corr_m3_map",
    "Thrust",
    "SFC",
    "N",
    "No_iteration",
    "Error",
    "delta_power",
    "TPower",
    "CPower",
    "MassError",
)

#: 1-based column index of each field.
RESULT_INDEX = {name: i + 1 for i, name in enumerate(RESULT_FIELDS)}


@dataclass
class Results:
    """One converged (or last-trial) operating point of the engine."""

    P1_o: float = 0.0
    P2_o: float = 0.0
    P3_o: float = 0.0
    P4_o: float = 0.0
    P5_o: float = 0.0
    P_5: float = 0.0
    T1_o: float = 0.0
    T2_o: float = 0.0
    T3_o: float = 0.0
    T4_o: float = 0.0
    T_5: float = 0.0
    reIN_c: float = 0.0
    PRc: float = 0.0
    EFF: float = 0.0
    corr_m1: float = 0.0
    reIN_T: float = 0.0
    TPR: float = 0.0
    TEFF: float = 0.0
    corr_m3_map: float = 0.0
    Thrust: float = 0.0
    SFC: float = 0.0
    N: float = 0.0
    No_iteration: int = 0
    Error: float = 0.0
    delta_power: float = 0.0
    TPower: float = 0.0
    CPower: float = 0.0
    MassError: float = 0.0

    # ------------------------------------------------------------------ aliases
    @property
    def rpm(self) -> float:
        """Shaft speed [rev/min] (column 22)."""
        return self.N

    @property
    def tit(self) -> float:
        """Turbine inlet temperature T03 [K] (column 9)."""
        return self.T3_o

    T03 = tit

    @property
    def mass_error_pct(self) -> float:
        return self.MassError

    @property
    def error(self) -> float:
        return self.Error

    # ------------------------------------------------------------- conversions
    def as_array(self) -> np.ndarray:
        """1-D float array of the 28 columns, in order."""
        values = []
        for field in fields(self):
            value = getattr(self, field.name)
            values.append(float(value))
        return np.asarray(values, dtype=float)

    def as_dict(self) -> dict:
        return {name: getattr(self, name) for name in RESULT_FIELDS}

    def as_tuple(self) -> tuple:
        return astuple(self)

    @classmethod
    def from_array(cls, values) -> "Results":
        array = np.asarray(values, dtype=float).ravel()
        if array.size != len(RESULT_FIELDS):
            raise ValueError(f"expected {len(RESULT_FIELDS)} values, got {array.size}")
        data = dict(zip(RESULT_FIELDS, array.tolist()))
        data["No_iteration"] = int(round(data["No_iteration"]))
        return cls(**data)

    def __getitem__(self, key):
        """Allow ``results["T3_o"]`` as well as positional ``results[8]``."""
        if isinstance(key, str):
            return getattr(self, key)
        return self.as_array()[key]
