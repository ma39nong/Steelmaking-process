"""Validation rules for Q3 source interfaces and raw labels."""

from __future__ import annotations

from typing import Any

import numpy as np

from .data_loader import RawHeatLabels


def _finite_summary(values: np.ndarray) -> dict[str, Any]:
    values = np.asarray(values, dtype=float)
    finite = np.isfinite(values)
    return {
        "count": int(values.size),
        "finite_count": int(finite.sum()),
        "missing_count": int((~finite).sum()),
        "min": float(np.nanmin(values)) if finite.any() else None,
        "max": float(np.nanmax(values)) if finite.any() else None,
    }


def validate_raw_labels(labels: RawHeatLabels) -> dict[str, Any]:
    sequence = np.asarray(labels.sequence, dtype=float)
    sequence_diff = np.diff(sequence)
    finite = np.isfinite(sequence)
    integer_sequence = finite.all() and np.all(sequence == np.floor(sequence))
    contiguous = integer_sequence and np.array_equal(sequence_diff, np.ones_like(sequence_diff))
    time_diff = np.diff(labels.time_s)
    wavelength_diff = np.diff(labels.wavelengths_nm)
    return {
        "heat_id": labels.heat_id,
        "sheet_name": labels.sheet_name,
        "source_path": str(labels.source_path),
        "original_headers": list(labels.original_headers),
        "records": int(sequence.size),
        "sequence_start": float(sequence[0]) if sequence.size else None,
        "sequence_end": float(sequence[-1]) if sequence.size else None,
        "sequence_integer": bool(integer_sequence),
        "sequence_contiguous": bool(contiguous),
        "sequence_duplicate_count": int(np.sum(sequence_diff == 0)),
        "time_start_s": float(labels.time_s[0]) if sequence.size else None,
        "time_end_s": float(labels.time_s[-1]) if sequence.size else None,
        "time_step_unique_s": np.unique(np.round(time_diff, 12)).tolist(),
        "wavelength_count": int(labels.wavelengths_nm.size),
        "wavelength_start_nm": float(labels.wavelengths_nm[0]),
        "wavelength_end_nm": float(labels.wavelengths_nm[-1]),
        "wavelength_step_min_nm": float(wavelength_diff.min()),
        "wavelength_step_max_nm": float(wavelength_diff.max()),
        "cumulative_oxygen": _finite_summary(labels.cumulative_oxygen),
        "co2": _finite_summary(labels.co2),
        "co": _finite_summary(labels.co),
        "zero_counts": {
            "cumulative_oxygen": int(np.sum(labels.cumulative_oxygen == 0)),
            "co2": int(np.sum(labels.co2 == 0)),
            "co": int(np.sum(labels.co == 0)),
        },
        "negative_counts": {
            "cumulative_oxygen": int(np.sum(labels.cumulative_oxygen < 0)),
            "co2": int(np.sum(labels.co2 < 0)),
            "co": int(np.sum(labels.co < 0)),
        },
    }


def validate_release_interface(
    interface: dict[str, np.ndarray | Any], expected_records: int | None = None
) -> dict[str, Any]:
    required = {"time", "wavelength", "raw", "reconstructed", "quality", "quality_grade"}
    missing = sorted(required.difference(interface))
    if missing:
        raise ValueError(f"Release interface is missing fields: {missing}")
    time = np.asarray(interface["time"])
    wavelength = np.asarray(interface["wavelength"])
    raw = np.asarray(interface["raw"])
    reconstructed = np.asarray(interface["reconstructed"])
    if raw.ndim != 2 or reconstructed.shape != raw.shape:
        raise ValueError(f"invalid spectral shapes: raw={raw.shape}, reconstructed={reconstructed.shape}")
    if time.shape != (raw.shape[0],) or wavelength.shape != (raw.shape[1],):
        raise ValueError("time/wavelength lengths do not match spectral matrix")
    if expected_records is not None and raw.shape[0] != expected_records:
        raise ValueError(f"record mismatch: release={raw.shape[0]}, raw={expected_records}")
    return {
        "records": int(raw.shape[0]),
        "wavelength_count": int(raw.shape[1]),
        "time_start_s": float(time[0]),
        "time_end_s": float(time[-1]),
        "time_step_unique_s": np.unique(np.round(np.diff(time), 12)).tolist(),
        "wavelength_start_nm": float(wavelength[0]),
        "wavelength_end_nm": float(wavelength[-1]),
        "raw_nonfinite_count": int((~np.isfinite(raw)).sum()),
        "reconstructed_nonfinite_count": int((~np.isfinite(reconstructed)).sum()),
        "quality_nonzero_count": int(np.count_nonzero(interface["quality"])),
        "statistical_repair_count": int(np.count_nonzero(interface.get("statistical_repair", 0))),
        "suspected_saturation_count": int(np.count_nonzero(interface.get("suspected_saturation", 0))),
        "offline": bool(np.asarray(interface.get("offline", False)).item()),
    }


def compare_time_axes(labels: RawHeatLabels, interface: dict[str, np.ndarray | Any]) -> dict[str, Any]:
    release_time = np.asarray(interface["time"], dtype=float)
    if release_time.shape != labels.time_s.shape:
        return {"shape_match": False, "max_abs_time_difference_s": None}
    difference = release_time - labels.time_s
    return {
        "shape_match": True,
        "max_abs_time_difference_s": float(np.max(np.abs(difference))),
        "mean_abs_time_difference_s": float(np.mean(np.abs(difference))),
    }
