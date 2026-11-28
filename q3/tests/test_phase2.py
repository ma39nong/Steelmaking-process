import numpy as np
import pytest
from pathlib import Path

from q3.src.data_loader import RawHeatLabels
from q3.src.label_builder import build_labels


def sample_labels() -> RawHeatLabels:
    return RawHeatLabels(
        heat_id="TEST",
        sheet_name="TEST",
        source_path=Path(__file__),
        wavelengths_nm=np.array([340.5, 340.9]),
        sequence=np.array([1.0, 2.0, 3.0, 4.0]),
        time_s=np.array([0.0, 0.5, 1.0, 1.5]),
        cumulative_oxygen=np.array([1.0, 2.0, 3.0, 4.0]),
        co2=np.array([10.0, 11.0, 12.0, 13.0]),
        co=np.array([20.0, 21.0, 22.0, 23.0]),
        original_headers=("Sequence", "Cumulative oxygen consumption", "CO₂ concentration", "CO concentration"),
    )


def test_raw_fixed_horizon_masks_unavailable_future_targets():
    y, mask, meta = build_labels(sample_labels(), "raw_fixed_horizon", [1.0], "co2")
    assert meta["horizons_s"] == [1.0]
    np.testing.assert_allclose(y[:2], [12.0, 13.0])
    assert np.isnan(y[2:]).all()
    assert mask.tolist() == [True, True, False, False]


def test_raw_multi_horizon_shape():
    y, mask, _ = build_labels(sample_labels(), "raw_multi_horizon", [0.0, 0.5], "co")
    assert y.shape == (4, 2)
    assert mask[:3].all()
    assert not mask[3, 1]
    assert y[0].tolist() == [20.0, 21.0]


def test_q2_modes_fail_closed():
    with pytest.raises(NotImplementedError):
        build_labels(sample_labels(), "q2_dynamic_alignment", [5.0], "co2")
