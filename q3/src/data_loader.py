"""Causal-safe loaders for the GitHub Problem 1 Release and raw XLSB labels."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any
import zipfile

import numpy as np
import pandas as pd


RAW_COLUMN_NAMES = (
    "Sequence",
    "Cumulative oxygen consumption",
    "CO₂ concentration",
    "CO concentration",
)


@dataclass(frozen=True)
class RawHeatLabels:
    heat_id: str
    sheet_name: str
    source_path: Path
    wavelengths_nm: np.ndarray
    sequence: np.ndarray
    time_s: np.ndarray
    cumulative_oxygen: np.ndarray
    co2: np.ndarray
    co: np.ndarray
    original_headers: tuple[str, str, str, str]


def _coerce_header(value: Any) -> str:
    return str(value).strip().replace("CO2", "CO₂")


def _canonical_column(value: Any) -> str:
    text = _coerce_header(value).replace(" ", "").lower()
    aliases = {
        "sequence": "Sequence",
        "序列": "Sequence",
        "序列sequence": "Sequence",
        "yqxh": "Cumulative oxygen consumption",
        "cumulativeoxygenconsumption": "Cumulative oxygen consumption",
        "累积耗氧量": "Cumulative oxygen consumption",
        "co₂concentration": "CO₂ concentration",
        "co2concentration": "CO₂ concentration",
        "co₂浓度": "CO₂ concentration",
        "co浓度": "CO concentration",
        "coconcentration": "CO concentration",
    }
    if text not in aliases:
        raise ValueError(f"unrecognized process header {value!r}")
    return aliases[text]


def _find_single_sheet(path: Path) -> str:
    sheets = pd.ExcelFile(path, engine="pyxlsb").sheet_names
    if len(sheets) != 1:
        raise ValueError(f"expected one sheet in {path.name}, found {sheets}")
    return sheets[0]


def _read_wavelength_header(path: Path, sheet_name: str) -> np.ndarray:
    header = pd.read_excel(
        path, sheet_name=sheet_name, engine="pyxlsb", header=None, nrows=1
    ).iloc[0]
    if _canonical_column(header.iloc[0]) != "Sequence":
        raise ValueError(f"first column is not Sequence in {path}")
    wavelengths = pd.to_numeric(header.iloc[1:2048], errors="coerce").to_numpy(float)
    if wavelengths.size != 2047 or not np.isfinite(wavelengths).all():
        raise ValueError(f"invalid wavelength header in {path}")
    return wavelengths


def read_raw_heat(path: str | Path, heat_id: str, sampling_step_s: float = 0.5) -> RawHeatLabels:
    """Read only the raw sequence, coordinates, and three process columns.

    The original XLSB is never modified. The time vector is derived from the
    recorded Sequence values, retaining gaps instead of replacing them with
    row indices.
    """

    source_path = Path(path)
    sheet_name = _find_single_sheet(source_path)
    wavelengths = _read_wavelength_header(source_path, sheet_name)
    data = pd.read_excel(
        source_path,
        sheet_name=sheet_name,
        engine="pyxlsb",
        header=0,
        usecols=[0, 2048, 2049, 2050],
    )
    original_headers = tuple(_coerce_header(c) for c in data.columns)
    data.columns = [_canonical_column(c) for c in data.columns]
    required = [
        "Sequence",
        "Cumulative oxygen consumption",
        "CO₂ concentration",
        "CO concentration",
    ]
    if list(data.columns) != required:
        raise ValueError(f"unexpected process columns in {source_path}: {data.columns.tolist()}")
    sequence = pd.to_numeric(data[required[0]], errors="coerce").to_numpy(float)
    time_s = (sequence - sequence[0]) * float(sampling_step_s)
    return RawHeatLabels(
        heat_id=heat_id,
        sheet_name=sheet_name,
        source_path=source_path,
        wavelengths_nm=wavelengths,
        sequence=sequence,
        time_s=time_s,
        cumulative_oxygen=pd.to_numeric(data[required[1]], errors="coerce").to_numpy(float),
        co2=pd.to_numeric(data[required[2]], errors="coerce").to_numpy(float),
        co=pd.to_numeric(data[required[3]], errors="coerce").to_numpy(float),
        original_headers=original_headers,
    )


def load_release_interface(
    release_zip: str | Path, heat_id: str
) -> dict[str, np.ndarray | Any]:
    """Load one Release interface without extracting or modifying the archive."""

    member = f"problem1/final/data/{heat_id}_interface.npz"
    with zipfile.ZipFile(release_zip) as archive:
        try:
            payload = archive.read(member)
        except KeyError as exc:
            raise FileNotFoundError(f"{member} is absent from {release_zip}") from exc
    with np.load(BytesIO(payload), allow_pickle=False) as data:
        return {key: data[key].copy() for key in data.files}
