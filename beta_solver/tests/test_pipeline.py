from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from beta_boom import (
    AuditedPropagationConfig,
    load_and_construct_source,
    propagate_audited_beta,
)


def test_end_to_end_pipeline_smoke(tmp_path: Path) -> None:
    x_eq = np.linspace(-0.2, 1.7, 801)
    pressure = 8.0 * np.tanh((x_eq - 0.1) / 0.02)
    pressure -= 6.0 * np.tanh((x_eq - 1.4) / 0.03)
    trace = tmp_path / "trace.csv"
    pd.DataFrame(
        {
            "aoa_deg": 0.0,
            "time_s": 0.8,
            "R_over_L": 1.0,
            "x_equivalent_over_L": x_eq,
            "delta_p_Pa": pressure,
            "valid_sample": 1,
        }
    ).to_csv(trace, index=False)
    tau, source_pressure, metadata, _ = load_and_construct_source(trace, grid_points=512)
    config = AuditedPropagationConfig(
        aircraft_altitude_m=300.0,
        range_steps=20,
        max_step_m=25.0,
        snapshot_count=4,
        molecular_relaxation_enabled=False,
        pldb_minimum_padded_duration_s=0.5,
    )
    summary, waveform, snapshots, bands = propagate_audited_beta(
        tau,
        source_pressure,
        metadata,
        config,
    )
    assert np.isfinite(summary["nasa_2025_incident"]["pldb"])
    assert summary["methodology_status"]["post_smoothing"] is False
    assert len(waveform) == 512
    assert not snapshots.empty
    assert len(bands) == 41
