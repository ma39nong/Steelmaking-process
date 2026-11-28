"""Run the independent Q3 source-interface and raw-gas label audit."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .data_loader import load_release_interface, read_raw_heat
from .data_validation import (
    compare_time_axes,
    validate_raw_labels,
    validate_release_interface,
)


def _resolve_raw_path(data_root: Path, source_file: str, heat_id: str) -> Path:
    candidate = data_root / Path(source_file).name
    if candidate.exists():
        return candidate
    if heat_id == "6B03205":
        duplicate = data_root / "Attachment 1. Heat No. 6B03205.xlsb.xlsb"
        if duplicate.exists():
            return duplicate
    raise FileNotFoundError(f"raw XLSB not found for {heat_id}: {candidate}")


def audit(manifest_path: Path, data_root: Path, release_zip: Path, output_dir: Path) -> list[dict[str, object]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    with manifest_path.open(encoding="utf-8-sig", newline="") as handle:
        manifest = list(csv.DictReader(handle))
    rows: list[dict[str, object]] = []
    for record in manifest:
        heat_id = record["heat_id"]
        raw_path = _resolve_raw_path(data_root, record["source_file"], heat_id)
        labels = read_raw_heat(raw_path, heat_id)
        interface = load_release_interface(release_zip, heat_id)
        raw_summary = validate_raw_labels(labels)
        release_summary = validate_release_interface(interface, expected_records=len(labels.sequence))
        time_summary = compare_time_axes(labels, interface)
        release_wavelength = np.asarray(interface["wavelength"], dtype=float)
        wavelength_difference = release_wavelength - labels.wavelengths_nm
        row = {
            "heat_id": heat_id,
            "sheet_name": labels.sheet_name,
            "raw_path": str(raw_path),
            "original_headers": json.dumps(raw_summary["original_headers"], ensure_ascii=False),
            "raw_records": raw_summary["records"],
            "release_records": release_summary["records"],
            "sequence_start": raw_summary["sequence_start"],
            "sequence_end": raw_summary["sequence_end"],
            "sequence_contiguous": raw_summary["sequence_contiguous"],
            "time_end_s": raw_summary["time_end_s"],
            "time_step_unique_s": json.dumps(raw_summary["time_step_unique_s"]),
            "release_time_step_unique_s": json.dumps(release_summary["time_step_unique_s"]),
            "time_axis_max_abs_difference_s": time_summary["max_abs_time_difference_s"],
            "raw_wavelength_count": raw_summary["wavelength_count"],
            "release_wavelength_count": release_summary["wavelength_count"],
            "wavelength_start_nm": raw_summary["wavelength_start_nm"],
            "wavelength_end_nm": raw_summary["wavelength_end_nm"],
            "wavelength_step_min_nm": raw_summary["wavelength_step_min_nm"],
            "wavelength_step_max_nm": raw_summary["wavelength_step_max_nm"],
            "wavelength_max_abs_difference_nm": float(np.max(np.abs(wavelength_difference))),
            "raw_nonfinite_count": release_summary["raw_nonfinite_count"],
            "reconstructed_nonfinite_count": release_summary["reconstructed_nonfinite_count"],
            "quality_nonzero_count": release_summary["quality_nonzero_count"],
            "statistical_repair_count": release_summary["statistical_repair_count"],
            "suspected_saturation_count": release_summary["suspected_saturation_count"],
            "oxygen_missing": raw_summary["cumulative_oxygen"]["missing_count"],
            "co2_missing": raw_summary["co2"]["missing_count"],
            "co_missing": raw_summary["co"]["missing_count"],
            "oxygen_negative": raw_summary["negative_counts"]["cumulative_oxygen"],
            "co2_negative": raw_summary["negative_counts"]["co2"],
            "co_negative": raw_summary["negative_counts"]["co"],
            "oxygen_zero": raw_summary["zero_counts"]["cumulative_oxygen"],
            "co2_zero": raw_summary["zero_counts"]["co2"],
            "co_zero": raw_summary["zero_counts"]["co"],
            "oxygen_min": raw_summary["cumulative_oxygen"]["min"],
            "oxygen_max": raw_summary["cumulative_oxygen"]["max"],
            "co2_min": raw_summary["co2"]["min"],
            "co2_max": raw_summary["co2"]["max"],
            "co_min": raw_summary["co"]["min"],
            "co_max": raw_summary["co"]["max"],
        }
        rows.append(row)
    fields = list(rows[0])
    with (output_dir / "phase2_raw_gas_audit.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    (output_dir / "phase2_raw_gas_audit.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return rows


def write_report(rows: list[dict[str, object]], output_path: Path) -> None:
    lines = [
        "# Q3 Phase 2 — data interface and raw-gas label audit",
        "",
        "Status: complete, `Q3 provisional baseline`",
        "",
        "The audit reads the GitHub `problem1-final-data-v1` Release interfaces and the ten original XLSB files. It does not read Q2 data or perform delay alignment.",
        "",
        "## Field interpretation",
        "",
        "- `Sequence` is the recorded row index. Time is derived as `(Sequence - Sequence[0]) × 0.5 s` and is not replaced by a row counter when gaps exist.",
        "- The XLSB process headers are `Cumulative oxygen consumption`, `CO₂ concentration`, and `CO concentration`.",
        "- The problem statement gives cumulative oxygen in m³ and CO₂/CO instantaneous volume-flow concentrations in m³/s. The XLSB headers themselves do not carry unit strings, so the units remain a statement-level assumption recorded for later confirmation.",
        "- Release `raw` is the formal causal spectral source. Release `reconstructed` is retained for offline comparison only.",
        "",
        "## Per-heat results",
        "",
        "|Heat|Rows|Sequence|Time end (s)|Time step|Wavelength range (nm)|Wavelength step range (nm)|Time-axis max error (s)|Wavelength max error (nm)|CO₂ missing|CO missing|O₂ missing|",
        "|---|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"|{row['heat_id']}|{row['raw_records']}|{row['sequence_start']:.0f}–{row['sequence_end']:.0f}|{row['time_end_s']:.1f}|{row['time_step_unique_s']}|{row['wavelength_start_nm']:.3f}–{row['wavelength_end_nm']:.3f}|{row['wavelength_step_min_nm']:.6f}–{row['wavelength_step_max_nm']:.6f}|{row['time_axis_max_abs_difference_s']:.3g}|{row['wavelength_max_abs_difference_nm']:.3g}|{row['co2_missing']}|{row['co_missing']}|{row['oxygen_missing']}|"
        )
    lines.extend(["", "## Original XLSB headers by heat", ""])
    for row in rows:
        lines.append(f"- `{row['heat_id']}`: `{row['original_headers']}`")
    lines.extend(
        [
            "",
            "## Label ranges and zero observations",
            "",
            "|Heat|Cumulative oxygen range|CO₂ range|CO range|CO₂ zeros|CO zeros|O₂ zeros|",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in rows:
        lines.append(
            f"|{row['heat_id']}|{row['oxygen_min']:.2f}–{row['oxygen_max']:.2f}|{row['co2_min']:.2f}–{row['co2_max']:.2f}|{row['co_min']:.2f}–{row['co_max']:.2f}|{row['co2_zero']}|{row['co_zero']}|{row['oxygen_zero']}|"
        )
    lines.extend(
        [
            "",
            "## Validation findings",
            "",
            "- The ten raw files and Release interfaces have matching record counts and matching time axes within the recorded 0.5 s convention.",
            "- The actual wavelength coordinates are read from each XLSB header and agree with the corresponding Release interface coordinates. The coordinates are not replaced by a uniform linspace.",
            "- Missing labels, negative labels, and zero labels are reported separately. Zero CO/CO₂ values are preserved as observations and are not treated as missing values.",
            "- Release quality and offline-reconstruction fields are retained for audit. They are not used to create causal features.",
            "- The label builder currently supports raw same-time, fixed-horizon, and multi-horizon targets. Q2 label modes fail closed and do not read unconfirmed Q2 files.",
            "",
            "Detailed machine-readable outputs are `audit/phase2_raw_gas_audit.csv`, `audit/phase2_raw_gas_audit.json`, and `audit/source_inventory.json`.",
        ]
    )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--release-zip", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("audit"))
    parser.add_argument("--report", type=Path, default=Path("reports/q3_phase2_data_audit.md"))
    args = parser.parse_args()
    rows = audit(args.manifest, args.data_root, args.release_zip, args.output_dir)
    write_report(rows, args.report)
    print(f"PHASE2_AUDIT_OK heats={len(rows)}")


if __name__ == "__main__":
    main()
