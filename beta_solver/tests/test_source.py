from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from beta_boom import load_and_construct_source


def _write_trace(path: Path, valid: bool = True) -> None:
    count = 2401
    x_eq = np.linspace(-0.2, 1.7, count)
    pressure = 8.0 * np.sin(2.0 * np.pi * (x_eq + 0.2) / 1.9)
    pressure += np.linspace(2.0, -1.0, count)
    pd.DataFrame(
        {
            "trial_target_absolute_angle_deg": 0.0,
            "time_s": 0.8,
            "R_over_L": 1.0,
            "x_equivalent_over_L": x_eq,
            "delta_p_Pa": pressure,
            "valid_sample": np.ones(count, dtype=int) if valid else np.r_[np.ones(count - 1), 0],
        }
    ).to_csv(path, index=False)


def test_source_is_padded_and_records_mapping_inputs(tmp_path: Path) -> None:
    trace = tmp_path / "trace.csv"
    _write_trace(trace)
    tau, pressure, metadata, frame = load_and_construct_source(
        trace,
        grid_points=1024,
        reference_length_m=30.0,
        freestream_velocity_m_s=400.0,
    )
    assert len(tau) == len(pressure) == len(frame) == 1024
    assert pressure[0] == 0.0 and pressure[-1] == 0.0
    assert metadata.source_radius_m == pytest.approx(30.0)
    assert metadata.reference_length_m == pytest.approx(30.0)
    assert metadata.freestream_velocity_m_s == pytest.approx(400.0)
    assert metadata.valid_fraction == 1.0


def test_invalid_probe_is_rejected(tmp_path: Path) -> None:
    trace = tmp_path / "invalid.csv"
    _write_trace(trace, valid=False)
    with pytest.raises(ValueError, match="fully valid extraction"):
        load_and_construct_source(trace)
