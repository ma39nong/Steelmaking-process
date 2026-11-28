# Q3 Phase 2 — data interface and raw-gas label audit

Status: complete, `Q3 provisional baseline`

The audit reads the GitHub `problem1-final-data-v1` Release interfaces and the ten original XLSB files. It does not read Q2 data or perform delay alignment.

## Field interpretation

- `Sequence` is the recorded row index. Time is derived as `(Sequence - Sequence[0]) × 0.5 s` and is not replaced by a row counter when gaps exist.
- The XLSB process headers are `Cumulative oxygen consumption`, `CO₂ concentration`, and `CO concentration`.
- The problem statement gives cumulative oxygen in m³ and CO₂/CO instantaneous volume-flow concentrations in m³/s. The XLSB headers themselves do not carry unit strings, so the units remain a statement-level assumption recorded for later confirmation.
- Release `raw` is the formal causal spectral source. Release `reconstructed` is retained for offline comparison only.

## Per-heat results

|Heat|Rows|Sequence|Time end (s)|Time step|Wavelength range (nm)|Wavelength step range (nm)|Time-axis max error (s)|Wavelength max error (nm)|CO₂ missing|CO missing|O₂ missing|
|---|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
|6B03205|1479|1–1479|739.0|[0.5]|340.535–1027.963|0.285000–0.377000|0|0|0|0|0|
|6B03206|1311|1–1311|655.0|[0.5]|340.535–1027.963|0.285000–0.377000|0|0|0|0|0|
|6B03270|1413|1–1413|706.0|[0.5]|340.535–1027.963|0.285000–0.377000|0|0|0|0|0|
|6B03271|1420|1–1420|709.5|[0.5]|340.535–1027.963|0.285000–0.377000|0|0|0|0|0|
|6C02057|775|1–775|387.0|[0.5]|339.390–1023.303|0.285000–0.374000|0|0|0|0|0|
|6C02058|1343|1–1343|671.0|[0.5]|339.390–1023.303|0.285000–0.374000|0|0|0|0|0|
|6C02059|1555|1–1555|777.0|[0.5]|339.390–1023.303|0.285000–0.374000|0|0|0|0|0|
|6C02060|1373|1–1373|686.0|[0.5]|339.390–1023.303|0.285000–0.374000|0|0|0|0|0|
|6C02107|1459|1–1459|729.0|[0.5]|339.390–1023.303|0.285000–0.374000|0|0|0|0|0|
|6C02108|1461|1–1461|730.0|[0.5]|339.390–1023.303|0.285000–0.374000|0|0|0|0|0|

## Original XLSB headers by heat

- `6B03205`: `["序列", "累积耗氧量", "CO₂浓度", "CO浓度"]`
- `6B03206`: `["Sequence", "YQXH", "CO₂ concentration", "CO concentration"]`
- `6B03270`: `["Sequence", "Cumulative oxygen consumption", "CO₂ concentration", "CO concentration"]`
- `6B03271`: `["Sequence", "Cumulative oxygen consumption", "CO₂ concentration", "CO concentration"]`
- `6C02057`: `["序列Sequence", "Cumulative oxygen consumption", "CO₂ concentration", "CO concentration"]`
- `6C02058`: `["Sequence", "Cumulative oxygen consumption", "CO₂ concentration", "CO concentration"]`
- `6C02059`: `["Sequence", "Cumulative oxygen consumption", "CO₂ concentration", "CO concentration"]`
- `6C02060`: `["Sequence", "Cumulative oxygen consumption", "CO₂ concentration", "CO concentration"]`
- `6C02107`: `["Sequence", "Cumulative oxygen consumption", "CO₂ concentration", "CO concentration"]`
- `6C02108`: `["Sequence", "Cumulative oxygen consumption", "CO₂ concentration", "CO concentration"]`

## Label ranges and zero observations

|Heat|Cumulative oxygen range|CO₂ range|CO range|CO₂ zeros|CO zeros|O₂ zeros|
|---|---:|---:|---:|---:|---:|---:|
|6B03205|2.17–3393.50|0.06–21.74|0.00–59.04|0|95|0|
|6B03206|2.07–3321.13|0.02–24.39|0.00–52.87|0|92|0|
|6B03270|2.23–3331.19|0.00–23.52|0.00–63.79|77|95|0|
|6B03271|2.28–3427.18|0.00–24.55|0.00–48.27|43|101|0|
|6C02057|3.03–3539.63|0.09–19.74|0.00–43.78|0|32|0|
|6C02058|1.30–3340.44|0.15–20.87|0.00–49.83|0|95|0|
|6C02059|0.00–3601.39|0.05–22.69|0.00–47.15|0|111|2|
|6C02060|0.00–3306.63|0.00–20.50|0.00–48.68|26|84|2|
|6C02107|1.13–3406.13|0.06–20.95|0.00–50.94|0|30|0|
|6C02108|1.41–3489.32|0.03–20.67|0.00–47.05|0|98|0|

## Validation findings

- The ten raw files and Release interfaces have matching record counts and matching time axes within the recorded 0.5 s convention.
- The actual wavelength coordinates are read from each XLSB header and agree with the corresponding Release interface coordinates. The coordinates are not replaced by a uniform linspace.
- Missing labels, negative labels, and zero labels are reported separately. Zero CO/CO₂ values are preserved as observations and are not treated as missing values.
- Release quality and offline-reconstruction fields are retained for audit. They are not used to create causal features.
- The label builder currently supports raw same-time, fixed-horizon, and multi-horizon targets. Q2 label modes fail closed and do not read unconfirmed Q2 files.

Detailed machine-readable outputs are `audit/phase2_raw_gas_audit.csv`, `audit/phase2_raw_gas_audit.json`, and `audit/source_inventory.json`.
