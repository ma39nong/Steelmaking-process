"""Switchable target labels for causal Q3 experiments."""

from __future__ import annotations

from typing import Iterable

import numpy as np

from .data_loader import RawHeatLabels


SUPPORTED_MODES = (
    "raw_no_alignment",
    "raw_fixed_horizon",
    "raw_multi_horizon",
    "q2_cleaned",
    "q2_dynamic_alignment",
)


def _future_index(time_s: np.ndarray, horizon_s: float) -> np.ndarray:
    target_time = time_s + float(horizon_s)
    index = np.searchsorted(time_s, target_time, side="left")
    valid = index < time_s.size
    result = np.where(valid, index, -1)
    return result.astype(int)


def build_labels(
    labels: RawHeatLabels,
    mode: str,
    horizons_s: Iterable[float] | None = None,
    target: str = "co2",
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    """Build raw labels and valid masks without alignment or interpolation.

    The Q2 modes deliberately fail closed. They define only the interface and
    cannot consume unconfirmed Q2 data in this phase.
    """

    if mode not in SUPPORTED_MODES:
        raise ValueError(f"unsupported label mode {mode!r}; choose from {SUPPORTED_MODES}")
    if target not in {"co2", "co", "cumulative_oxygen"}:
        raise ValueError(f"unsupported target {target!r}")
    if mode in {"q2_cleaned", "q2_dynamic_alignment"}:
        raise NotImplementedError(f"{mode} is reserved and cannot read Q2 data in this phase")
    values = np.asarray(getattr(labels, target), dtype=float)
    if mode == "raw_no_alignment":
        return values.copy(), np.isfinite(values), {"mode": mode, "target": target}
    horizons = [float(x) for x in horizons_s] if horizons_s is not None else []
    if not horizons or any(x < 0 for x in horizons):
        raise ValueError("horizons_s must contain non-negative values")
    indices = np.column_stack([_future_index(labels.time_s, x) for x in horizons])
    valid = indices >= 0
    output = np.full(indices.shape, np.nan, dtype=float)
    for col in range(indices.shape[1]):
        ok = valid[:, col]
        output[ok, col] = values[indices[ok, col]]
    valid &= np.isfinite(output)
    if mode == "raw_fixed_horizon" and output.shape[1] != 1:
        raise ValueError("raw_fixed_horizon requires exactly one horizon")
    if mode == "raw_fixed_horizon":
        output = output[:, 0]
        valid = valid[:, 0]
    return output, valid, {"mode": mode, "target": target, "horizons_s": horizons}
